#!/bin/bash

SOURCE_DIR=transcriptions/fr
OUTPUT_DIR=generated/transcriptions/fr

rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/markdown"
mkdir -p "$OUTPUT_DIR/epub"

# create merged markdown files
ls -1 "$SOURCE_DIR" | xargs -I{} bash -c "cat $SOURCE_DIR/{}/* > $OUTPUT_DIR/markdown/{}.md"

# create epubs
ls -1 "$OUTPUT_DIR/markdown" | xargs -I{} bash -c "ebook-convert $OUTPUT_DIR/markdown/{} $OUTPUT_DIR/epub/{}.epub --max-toc-links 0 --markdown-extensions meta,toc --toc-filter '^(\[|\(|GENERIQUE|Générique|FIN)'"
rename 's/\.md//' "$OUTPUT_DIR"/epub/*.epub
