#!/usr/bin/env python3
"""Append the standard 512-byte DuckDB loadable extension metadata footer.

Adapted from DuckDB's official `extension-ci-tools/scripts/append_extension_metadata.py`
for standalone Stable C Extension API v1 (`--abi-type C_STRUCT -dv v1.2.0`) builds.
"""
from __future__ import annotations

import argparse
import os
import shutil


def start_signature() -> bytes:
    # WebAssembly custom-section framing ("duckdb_signature", 512-byte payload)
    # expected immediately before the 512-byte metadata block in all DuckDB extensions.
    encoded = bytearray()
    encoded.append(0)    # custom section id = 0
    encoded.append(147)  # ULEB128(531) = [0x93, 0x04] (1 + 16 + 2 + 8*32 + 256)
    encoded.append(4)
    encoded.append(16)   # section name length = 16
    encoded.extend(b"duckdb_signature")
    encoded.append(128)  # ULEB128(512) = [0x80, 0x04]
    encoded.append(4)
    return bytes(encoded)


def padded_byte_string(value: str) -> bytes:
    encoded = value.encode("ascii")
    if len(encoded) > 32:
        raise ValueError(f"Metadata field exceeds 32 ASCII bytes: {value!r}")
    return encoded + (b"\x00" * (32 - len(encoded)))


def _read_nonempty_file(path: str, label: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        content = fh.read().strip()
    if not content:
        raise ValueError(f"{label} file is empty: {path}")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append extension metadata footer to a loadable DuckDB C API v1 extension"
    )
    parser.add_argument("-l", "--library-file", type=str, required=True, help="Path to compiled shared library")
    parser.add_argument("-n", "--extension-name", type=str, required=True, help="Extension name (e.g. hsk)")
    parser.add_argument("-o", "--out-file", type=str, default="", help="Output .duckdb_extension path")
    parser.add_argument("-p", "--duckdb-platform", type=str, default="", help="DuckDB platform identifier")
    parser.add_argument("-pf", "--duckdb-platform-file", type=str, default="", help="File containing DuckDB platform")
    parser.add_argument(
        "-dv",
        "--duckdb-version",
        type=str,
        required=True,
        help="C API version (e.g. v1.2.0 for C_STRUCT)",
    )
    parser.add_argument("-ev", "--extension-version", type=str, default="", help="Extension version (e.g. v0.2.0)")
    parser.add_argument("-evf", "--extension-version-file", type=str, default="", help="File containing extension version")
    parser.add_argument(
        "--abi-type",
        type=str,
        default="C_STRUCT",
        help="DuckDB ABI type (must be C_STRUCT for Stable C Extension API v1)",
    )

    args = parser.parse_args()

    if args.abi_type != "C_STRUCT":
        raise ValueError(
            f"Unsupported --abi-type {args.abi_type!r}: hsk targets Stable C Extension API v1 (C_STRUCT), "
            "never C_STRUCT_UNSTABLE."
        )

    if args.duckdb_platform:
        platform_str = args.duckdb_platform.strip()
    elif args.duckdb_platform_file:
        platform_str = _read_nonempty_file(args.duckdb_platform_file, "Platform")
    else:
        raise ValueError("Specify --duckdb-platform (-p) or --duckdb-platform-file (-pf)")

    if args.extension_version:
        ext_version = args.extension_version.strip()
    elif args.extension_version_file:
        ext_version = _read_nonempty_file(args.extension_version_file, "Extension version")
    else:
        ext_version = "v0.2.0"

    out_file = args.out_file if args.out_file else f"{args.extension_name}.duckdb_extension"
    out_dir = os.path.dirname(os.path.abspath(out_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_tmp = f"{out_file}.tmp"

    shutil.copyfile(args.library_file, out_tmp)
    with open(out_tmp, "ab") as fh:
        fh.write(start_signature())
        fh.write(padded_byte_string(""))                    # FIELD8 (unused)
        fh.write(padded_byte_string(""))                    # FIELD7 (unused)
        fh.write(padded_byte_string(""))                    # FIELD6 (unused)
        fh.write(padded_byte_string(args.abi_type))         # FIELD5 (abi_type = C_STRUCT)
        fh.write(padded_byte_string(ext_version))           # FIELD4 (extension_version)
        fh.write(padded_byte_string(args.duckdb_version))   # FIELD3 (duckdb C API version = v1.2.0)
        fh.write(padded_byte_string(platform_str))          # FIELD2 (duckdb_platform)
        fh.write(padded_byte_string("4"))                   # FIELD1 (footer format version = "4")
        fh.write(b"\x00" * 256)                             # 256-byte unsigned signature slot

    os.replace(out_tmp, out_file)
    print(
        f"Created {out_file} (platform={platform_str}, abi={args.abi_type}, "
        f"capi={args.duckdb_version}, ext_version={ext_version})"
    )


if __name__ == "__main__":
    main()
