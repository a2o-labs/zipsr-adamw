#!/bin/bash -eu
# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
WHEEL_DIR="$(mktemp -d)"
python3 -m pip wheel --no-deps --no-build-isolation -w "${WHEEL_DIR}" .
python3 -m pip install --no-deps "${WHEEL_DIR}"/*.whl
rm -rf "${WHEEL_DIR}"
cp fuzz/fuzz_schema.py "$OUT/fuzz_schema.py"
chmod +x "$OUT/fuzz_schema.py"
compile_python_fuzzer "$OUT/fuzz_schema.py"
