"""
Custom exceptions for the Storage Benchmark project.
"""


class StorageBenchmarkError(Exception):
    """Base exception for the entire project."""
    pass


class SchemaFidelityError(StorageBenchmarkError):
    """Raised when loaded data does not match the expected schema."""
    pass


class StorageWriteError(StorageBenchmarkError):
    """Raised when writing data to storage fails."""
    pass


class StorageReadError(StorageBenchmarkError):
    """Raised when reading data from storage fails."""
    pass


class DataIntegrityError(StorageBenchmarkError):
    """Raised when checksum or data validation fails."""
    pass


class BenchmarkConfigurationError(StorageBenchmarkError):
    """Raised when benchmark configuration is invalid."""
    pass


class MemoryLimitExceededError(StorageBenchmarkError):
    """Raised when an operation exceeds its configured memory limit."""
    pass