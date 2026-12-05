"""Verify transported media by content when filesystem timestamp precision differs."""
from weighted_retrieval import sha


def validate_media_file(path, row, receipt=None):
    stat = path.stat()
    if stat.st_size != row["size"]:
        raise ValueError("Photo size differs from frozen inventory")
    if stat.st_mtime_ns == row["mtime_ns"]:
        return "size_and_mtime"
    if (not isinstance(receipt, dict) or receipt.get("size") != row["size"]
            or receipt.get("source_mtime_ns") != row["mtime_ns"]
            or receipt.get("local_mtime_ns") != stat.st_mtime_ns
            or receipt.get("sha256") != sha(path)):
        raise ValueError("Photo changed or lacks verified transport provenance")
    return "verified_transport_sha256"
