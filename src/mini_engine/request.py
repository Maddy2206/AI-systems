"""One generation request and its lifecycle (PLUMBING)."""
from dataclasses import dataclass, field
from enum import Enum


class State(Enum):
    WAITING = "waiting"    # not in the cache; needs a prefill
    RUNNING = "running"    # in the cache; decodes one token per step
    FINISHED = "finished"


@dataclass(eq=False)  # compare by identity
class Request:
    id: int
    prompt: list[int]
    max_new_tokens: int
    output: list[int] = field(default_factory=list)
    state: State = State.WAITING
    num_preemptions: int = 0
    arrival_time: float = 0.0
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def tokens(self) -> list[int]:
        """Everything known so far. A prefill runs over all of it, which is what
        lets a preempted request resume."""
        return self.prompt + self.output

    @property
    def num_tokens(self) -> int:
        """Also the cache size needed AFTER this request's next step, for both
        prefill and decode (the newest output token is not cached yet)."""
        return len(self.prompt) + len(self.output)

    @property
    def done(self) -> bool:
        return len(self.output) >= self.max_new_tokens

    def record_token(self, token: int, now: float) -> None:
        if self.first_token_time is None:
            self.first_token_time = now
        self.output.append(token)
        if self.done:
            self.finish_time = now
