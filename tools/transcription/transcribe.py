import argparse
from collections import Counter
import gc
import os
from pathlib import Path
import time
import av
import numpy as np
from pyannote.audio import Inference, Model
import torch
import whisperx

# ==============================================================================
# CONFIGURATION PARAMETERS
# ==============================================================================

# --- File & Language Settings ---
VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".m4v"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
FRENCH_LANG_CODES = {"fre", "fra", "fr"}
DEFAULT_OUTPUT_DIR = Path("./Scripts_VF")
CHUNK_SIZE = 12  # Number of episodes processed per batch to limit system RAM usage

# --- Stage 1: Whisper Transcription ---
MODEL_NAME = "large-v3"
BEAM_SIZE = 5
VAD_ONSET = 0.45  # Speech start probability threshold (lower = more sensitive)
VAD_OFFSET = 0.35  # Speech end probability threshold
MIN_SILENCE_DURATION_MS = 140  # Minimum pause duration to split segments
SPEECH_PAD_MS = 150  # Audio padding kept around detected speech boundaries

# Names only (no full sentences) to prevent Whisper from hallucinating prompt text during music transitions
INITIAL_PROMPT = (
    "Rachel Green, Monica Geller, Phoebe Buffay, Joey Tribbiani, Chandler Bing, "
    "Ross Geller, Gunther, Central Perk, Janice, Carol, Susan, Ben, Emma, Mike, Richard."
)

# --- Stage 3: Pyannote Speaker Diarization ---
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
CLUSTERING_METHOD = "centroid"
MIN_CLUSTER_SIZE = 12  # Minimum frames required to form a distinct speaker cluster
CLUSTERING_THRESHOLD = 0.45  # Distance threshold to merge clusters (lower = stricter separation)
MIN_SPEAKERS = 4  # Minimum expected speakers per episode
MAX_SPEAKERS = 12  # Maximum expected speakers per episode

# --- Stage 3: Sentence Splitting & Voice Profile Matching ---
EMBEDDING_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
SIMILARITY_THRESHOLD = 0.48  # Minimum cosine similarity (0.0 to 1.0) to assign a character name
MIN_REF_CLIP_SECONDS = 1.0  # Minimum duration for reference voice clips
MIN_SEGMENT_SECONDS_FOR_DIRECT_ID = 0.65  # Minimum line length to identify directly without cluster fallback
MAX_SEGMENTS_PER_CLUSTER_PROFILE = 25  # Max segments sampled to compute a cluster's fallback voice profile
SPLIT_ON_SENTENCE_PUNCTUATION = True  # Split multi-sentence segments at '.', '?', '!' to separate rapid exchanges
SENTENCE_END_CHARS = (".", "?", "!", "…")

# ==============================================================================


def get_inference_config() -> tuple[str, str, int]:
    """Select CUDA float16 (with conservative batch size for 4GB VRAM) or CPU int8."""
    if torch.cuda.is_available():
        return "cuda", "float16", 4
    return "cpu", "int8", 8


def clear_gpu_memory() -> None:
    """Release cached VRAM between pipeline stages to prevent OOM on 4GB GPUs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into a readable string (e.g., 1m 24s)."""
    total_secs = int(round(seconds))
    hours, remainder = divmod(total_secs, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{seconds:.1f}s"


def extract_french_audio_array(video_path: Path) -> np.ndarray | None:
    """Extract the French audio track as a 16kHz mono float32 NumPy array using PyAV."""
    with av.open(str(video_path)) as container:
        audio_streams = container.streams.audio
        if not audio_streams:
            return None

        target_stream = None
        for stream in audio_streams:
            lang = (stream.metadata.get("language") or "").lower()
            title = (stream.metadata.get("title") or "").lower()
            if lang in FRENCH_LANG_CODES or "french" in title or "français" in title or "vf" in title.split():
                target_stream = stream
                break

        if target_stream is None:
            if len(audio_streams) == 1:
                target_stream = audio_streams[0]
            else:
                return None

        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = []

        for packet in container.demux(target_stream):
            for frame in packet.decode():
                for resampled_frame in resampler.resample(frame):
                    chunks.append(resampled_frame.to_ndarray().flatten())

        if not chunks:
            return None

        audio_int16 = np.concatenate(chunks)
        return audio_int16.astype(np.float32) / 32768.0


def load_reference_audio(audio_path: Path) -> np.ndarray | None:
    """Load any reference audio clip as a 16kHz mono float32 NumPy array using PyAV."""
    with av.open(str(audio_path)) as container:
        if not container.streams.audio:
            return None

        target_stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = []

        for packet in container.demux(target_stream):
            for frame in packet.decode():
                for resampled_frame in resampler.resample(frame):
                    chunks.append(resampled_frame.to_ndarray().flatten())

        if not chunks:
            return None

        audio_int16 = np.concatenate(chunks)
        return audio_int16.astype(np.float32) / 32768.0


def load_voice_profiles(
    voices_dir: Path,
    hf_token: str,
    device: str,
) -> tuple[Inference | None, dict[str, list[np.ndarray]]]:
    """Store individual normalized embeddings for every reference clip per character."""
    if not voices_dir or not voices_dir.exists():
        return None, {}

    character_files: dict[str, list[Path]] = {}
    for item in sorted(voices_dir.iterdir()):
        if item.is_dir():
            clips = sorted(
                p for p in item.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
            )
            if clips:
                character_files.setdefault(item.name, []).extend(clips)
        elif item.is_file() and item.suffix.lower() in AUDIO_EXTENSIONS:
            char_name = item.stem.split("_")[0]
            character_files.setdefault(char_name, []).append(item)

    if not character_files:
        print(f"Warning: no audio reference files found in {voices_dir}")
        return None, {}

    emb_model = Model.from_pretrained(EMBEDDING_MODEL, token=hf_token)
    inference = Inference(emb_model, window="whole", device=torch.device(device))

    min_samples = int(MIN_REF_CLIP_SECONDS * 16000)
    profiles: dict[str, list[np.ndarray]] = {}

    for char_name, files in character_files.items():
        char_embeddings: list[np.ndarray] = []
        total_duration = 0.0

        for file_path in files:
            audio = load_reference_audio(file_path)
            if audio is None or len(audio) < min_samples:
                print(f"Warning: skipping invalid or too short clip '{file_path.name}'")
                continue

            waveform = torch.from_numpy(audio).unsqueeze(0)
            emb = inference({"waveform": waveform, "sample_rate": 16000})
            norm = np.linalg.norm(emb)
            if norm > 0:
                char_embeddings.append(emb / norm)
                total_duration += len(audio) / 16000

        if char_embeddings:
            profiles[char_name] = char_embeddings
            print(
                f"  Loaded voice profile: {char_name} "
                f"({len(char_embeddings)} distinct clips, {format_duration(total_duration)} total)"
            )

    return inference, profiles


def split_segments_at_sentences(segments: list[dict]) -> list[dict]:
    """Split multi-sentence Whisper segments at sentence-ending punctuation (., ?, !)."""
    if not SPLIT_ON_SENTENCE_PUNCTUATION:
        return segments

    sentence_segments: list[dict] = []

    for seg in segments:
        words = seg.get("words")
        if not words:
            sentence_segments.append(seg)
            continue

        current_words: list[dict] = []

        for w in words:
            current_words.append(w)
            word_text = w.get("word", "").strip()

            if word_text.endswith(SENTENCE_END_CHARS):
                valid_starts = [item["start"] for item in current_words if "start" in item]
                valid_ends = [item["end"] for item in current_words if "end" in item]

                if valid_starts and valid_ends:
                    duration = valid_ends[-1] - valid_starts[0]
                    # Avoid splitting abbreviations or spelled letters (e.g., "M.", "B. O. S.")
                    if duration >= 0.6:
                        sentence_segments.append({
                            "start": valid_starts[0],
                            "end": valid_ends[-1],
                            "text": " ".join(item["word"].strip() for item in current_words),
                            "speaker": w.get("speaker") or seg.get("speaker", "SPEAKER_UNKNOWN"),
                        })
                        current_words = []

        if current_words:
            valid_starts = [item["start"] for item in current_words if "start" in item]
            valid_ends = [item["end"] for item in current_words if "end" in item]
            if valid_starts and valid_ends:
                sentence_segments.append({
                    "start": valid_starts[0],
                    "end": valid_ends[-1],
                    "text": " ".join(item["word"].strip() for item in current_words),
                    "speaker": current_words[0].get("speaker") or seg.get("speaker", "SPEAKER_UNKNOWN"),
                })

    return sentence_segments


def score_embedding(
    seg_emb: np.ndarray,
    profiles: dict[str, list[np.ndarray]],
) -> tuple[str | None, float]:
    """Return the best matching character name and its max cosine similarity score."""
    best_char = None
    best_score = -1.0

    for char_name, ref_list in profiles.items():
        score = max(float(np.dot(seg_emb, ref_emb)) for ref_emb in ref_list)
        if score > best_score:
            best_score = score
            best_char = char_name

    return best_char, best_score


def assign_character_names(
    audio: np.ndarray,
    segments: list[dict],
    inference: Inference,
    profiles: dict[str, list[np.ndarray]],
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[str]:
    """Identify speakers per sentence directly, falling back to cluster majority vote for short lines."""
    min_direct_samples = int(MIN_SEGMENT_SECONDS_FOR_DIRECT_ID * 16000)
    direct_labels: list[str | None] = [None] * len(segments)
    cluster_votes: dict[str, Counter] = {}
    cluster_scores: dict[str, dict[str, list[float]]] = {}

    for idx, seg in enumerate(segments):
        raw_spk = seg.get("speaker", "SPEAKER_UNKNOWN")
        start_sample = int(seg["start"] * 16000)
        end_sample = int(seg["end"] * 16000)

        if end_sample - start_sample < min_direct_samples:
            continue

        chunk = audio[start_sample:end_sample]
        waveform = torch.from_numpy(chunk).unsqueeze(0)
        emb = inference({"waveform": waveform, "sample_rate": 16000})
        norm = np.linalg.norm(emb)
        if norm == 0:
            continue

        seg_emb = emb / norm
        best_char, best_score = score_embedding(seg_emb, profiles)

        for char_name, ref_list in profiles.items():
            score = max(float(np.dot(seg_emb, ref_emb)) for ref_emb in ref_list)
            cluster_scores.setdefault(raw_spk, {}).setdefault(char_name, []).append(score)

        if best_char is not None and best_score >= threshold:
            direct_labels[idx] = best_char
            cluster_votes.setdefault(raw_spk, Counter())[best_char] += 1

    # Build fallback mapping per Pyannote cluster for short lines (< MIN_SEGMENT_SECONDS_FOR_DIRECT_ID)
    cluster_fallback: dict[str, str] = {}
    for raw_spk in sorted(cluster_scores.keys()):
        char_percentiles = {
            char: float(np.percentile(scores[:MAX_SEGMENTS_PER_CLUSTER_PROFILE], 75))
            for char, scores in cluster_scores[raw_spk].items()
        }
        scores_debug = ", ".join(f"{c}={s:.2f}" for c, s in sorted(char_percentiles.items()))

        if raw_spk in cluster_votes and cluster_votes[raw_spk]:
            top_char, count = cluster_votes[raw_spk].most_common(1)[0]
            cluster_fallback[raw_spk] = top_char
            print(f"    Cluster {raw_spk} -> {top_char} ({count} direct hits | {scores_debug})")
        else:
            best_char = max(char_percentiles, key=char_percentiles.get)
            if char_percentiles[best_char] >= threshold:
                cluster_fallback[raw_spk] = best_char
                print(f"    Cluster {raw_spk} -> {best_char} (fallback | {scores_debug})")
            else:
                print(f"    Cluster {raw_spk} -> unmatched ({scores_debug})")

    resolved_speakers: list[str] = []
    for idx, seg in enumerate(segments):
        if direct_labels[idx] is not None:
            resolved_speakers.append(direct_labels[idx])
        else:
            raw_spk = seg.get("speaker", "SPEAKER_UNKNOWN")
            resolved_speakers.append(cluster_fallback.get(raw_spk, raw_spk))

    return resolved_speakers


def format_srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)."""
    millis = int(round(seconds * 1000))
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, ms = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def process_batch(
    video_items: list[tuple[Path, Path, Path, str]],
    device: str,
    compute_type: str,
    batch_size: int,
    hf_token: str,
    voices_dir: Path | None,
    threshold: float,
    force: bool = False,
) -> None:
    """Run transcription, alignment, and diarization stage-by-stage to fit cleanly in 4GB VRAM."""
    pending = []
    for video_path, txt_output, srt_output, label in video_items:
        if txt_output.exists() and not force:
            print(f"Skipping (already done): {label}")
        else:
            pending.append((video_path, txt_output, srt_output, label))

    if not pending:
        print("All files are already transcribed.")
        return

    # --- STAGE 1: Whisper Transcription ---
    print(f"\n[Stage 1/3] Loading Whisper '{MODEL_NAME}' ({device}/{compute_type})...")
    asr_model = whisperx.load_model(
        MODEL_NAME,
        device=device,
        compute_type=compute_type,
        language="fr",
        asr_options={
            "beam_size": BEAM_SIZE,
            "condition_on_previous_text": False,
            "initial_prompt": INITIAL_PROMPT,
        },
        vad_options={
            "vad_onset": VAD_ONSET,
            "vad_offset": VAD_OFFSET,
            "min_silence_duration_ms": MIN_SILENCE_DURATION_MS,
            "speech_pad_ms": SPEECH_PAD_MS,
        },
    )

    transcribed_items = []
    for video_path, txt_output, srt_output, label in pending:
        step_start = time.perf_counter()
        audio = extract_french_audio_array(video_path)
        if audio is None:
            print(f"Warning - no French track found: {label}")
            continue

        result = asr_model.transcribe(audio, batch_size=batch_size, language="fr")
        transcribed_items.append((audio, result, txt_output, srt_output, label))
        print(f"  Transcribed {label} in {format_duration(time.perf_counter() - step_start)}")

    del asr_model
    clear_gpu_memory()

    if not transcribed_items:
        return

    # --- STAGE 2: Phonetic Alignment ---
    print(f"\n[Stage 2/3] Loading alignment model on {device}...")
    align_model, align_metadata = whisperx.load_align_model(language_code="fr", device=device)

    aligned_items = []
    for audio, result, txt_output, srt_output, label in transcribed_items:
        step_start = time.perf_counter()
        aligned = whisperx.align(
            result["segments"],
            align_model,
            align_metadata,
            audio,
            device=device,
            return_char_alignments=False,
        )
        aligned_items.append((audio, aligned, txt_output, srt_output, label))
        print(f"  Aligned {label} in {format_duration(time.perf_counter() - step_start)}")

    del align_model, align_metadata, transcribed_items
    clear_gpu_memory()

    # --- STAGE 3: Pyannote Speaker Diarization & Voice Identification ---
    print(f"\n[Stage 3/3] Loading Pyannote diarization model on {device}...")
    diarize_model = whisperx.diarize.DiarizationPipeline(
        model_name=DIARIZATION_MODEL,
        token=hf_token,
        device=device,
    )
    diarize_model.model.instantiate({
        "clustering": {
            "method": CLUSTERING_METHOD,
            "min_cluster_size": MIN_CLUSTER_SIZE,
            "threshold": CLUSTERING_THRESHOLD,
        }
    })

    emb_inference, voice_profiles = (None, {})
    if voices_dir is not None:
        emb_inference, voice_profiles = load_voice_profiles(voices_dir, hf_token, device)

    for audio, aligned, txt_output, srt_output, label in aligned_items:
        step_start = time.perf_counter()
        diarize_segments = diarize_model(
            audio,
            min_speakers=MIN_SPEAKERS,
            max_speakers=MAX_SPEAKERS,
        )
        final_result = whisperx.assign_word_speakers(diarize_segments, aligned)
        segments = split_segments_at_sentences(final_result["segments"])

        if emb_inference is not None and voice_profiles:
            resolved_speakers = assign_character_names(
                audio,
                segments,
                emb_inference,
                voice_profiles,
                threshold=threshold,
            )
        else:
            resolved_speakers = [seg.get("speaker", "SPEAKER_UNKNOWN") for seg in segments]

        txt_output.parent.mkdir(parents=True, exist_ok=True)
        lines_txt = []
        lines_srt = []
        current_speaker = None
        current_lines = []

        for seg_idx, (segment, speaker) in enumerate(zip(segments, resolved_speakers), start=1):
            text = segment["text"].strip()

            if speaker != current_speaker:
                if current_speaker is not None:
                    lines_txt.append(f"[{current_speaker}] {' '.join(current_lines)}")
                current_speaker = speaker
                current_lines = [text]
            else:
                current_lines.append(text)

            lines_srt.append(
                f"{seg_idx}\n"
                f"{format_srt_timestamp(segment['start'])} --> {format_srt_timestamp(segment['end'])}\n"
                f"[{speaker}] {text}\n"
            )

        if current_speaker is not None:
            lines_txt.append(f"[{current_speaker}] {' '.join(current_lines)}")

        txt_output.write_text("\n\n".join(lines_txt) + "\n", encoding="utf-8")
        srt_output.write_text("\n".join(lines_srt), encoding="utf-8")
        print(f"  Diarized & saved {label} in {format_duration(time.perf_counter() - step_start)}")

    del diarize_model, emb_inference
    clear_gpu_memory()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe and diarize French audio tracks using WhisperX."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a single video file or a directory containing videos.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help=f"Output directory (defaults to next to the file, or '{DEFAULT_OUTPUT_DIR}' for a directory).",
    )
    parser.add_argument(
        "-v", "--voices",
        type=Path,
        default=None,
        help="Directory containing reference voice clips (e.g., Chandler_1.wav, Joey_1.wav).",
    )
    parser.add_argument(
        "-t", "--threshold",
        type=float,
        default=SIMILARITY_THRESHOLD,
        help=f"Cosine similarity threshold for speaker matching (default: {SIMILARITY_THRESHOLD}).",
    )
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Overwrite existing .txt and .srt output files instead of skipping them.",
    )
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("Error: HF_TOKEN environment variable is required for Pyannote speaker diarization.")
        return

    target: Path = args.input_path
    if not target.exists():
        print(f"Error: '{target}' does not exist.")
        return

    device, compute_type, batch_size = get_inference_config()
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)

    batch_start = time.perf_counter()
    video_items: list[tuple[Path, Path, Path, str]] = []

    if target.is_file():
        if target.suffix.lower() not in VIDEO_EXTENSIONS:
            print(f"Error: unsupported file extension '{target.suffix}'.")
            return

        out_dir = args.output if args.output is not None else target.parent
        txt_output = out_dir / target.with_suffix(".txt").name
        srt_output = out_dir / target.with_suffix(".srt").name
        video_items.append((target, txt_output, srt_output, target.name))

    elif target.is_dir():
        out_dir = args.output if args.output is not None else DEFAULT_OUTPUT_DIR
        video_files = sorted(
            p for p in target.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not video_files:
            print(f"No video files found in {target.resolve()}")
            return

        for idx, video_path in enumerate(video_files, start=1):
            relative_path = video_path.relative_to(target)
            txt_output = out_dir / relative_path.with_suffix(".txt")
            srt_output = out_dir / relative_path.with_suffix(".srt")
            video_items.append((
                video_path,
                txt_output,
                srt_output,
                f"[{idx}/{len(video_files)}] {relative_path}",
            ))

    for start_idx in range(0, len(video_items), CHUNK_SIZE):
        chunk = video_items[start_idx:start_idx + CHUNK_SIZE]
        process_batch(
            chunk,
            device,
            compute_type,
            batch_size,
            hf_token,
            args.voices,
            args.threshold,
            force=args.force,
        )

    print(f"\nAll finished in {format_duration(time.perf_counter() - batch_start)}.")


if __name__ == "__main__":
    main()

