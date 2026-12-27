#!/bin/sh
# Downloads the two public data sets into bench/data. About 500 MB. The articles in CEDAR keep their own licences.
set -e
cd "$(dirname "$0")"
mkdir -p data/wikisql
[ -d data/CEDAR ] || git clone --depth 1 https://github.com/TharushiJay/CEDAR data/CEDAR
base='https://huggingface.co/datasets/Salesforce/wikisql/resolve/refs%2Fconvert%2Fparquet/default'
for part in train:train validation:dev test:test; do
  [ -f "data/wikisql/${part#*:}.parquet" ] || curl -fL -o "data/wikisql/${part#*:}.parquet" "$base/${part%:*}/0000.parquet"
done
