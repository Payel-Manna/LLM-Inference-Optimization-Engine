from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryStats:
    capacity_bytes: int
    used_bytes: int
    free_bytes: int
    active_sequences: int
    allocated_tokens: int

    @property
    def utilization(self) -> float:
        if self.capacity_bytes == 0:
            return 0.0

        return self.used_bytes / self.capacity_bytes

    @property
    def used_mib(self) -> float:
        return self.used_bytes / (1024 ** 2)

    @property
    def free_mib(self) -> float:
        return self.free_bytes / (1024 ** 2)