#!/bin/sh
# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

set -eu
cd "$(dirname "$0")"
exec python -B reproduce.py --build "$@"
