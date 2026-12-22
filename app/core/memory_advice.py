"""Turns "out of memory" into something an operator can act on.

Training uses the pictures in the size they were taken.  Large camera pictures can need more memory
than the PC has, and the error that ends the training is then often a follow-up error that does not
mention memory at all.  So the whole chain of errors is looked at.
"""

from __future__ import annotations

_SIGNS = (
    "out of memory",
    "not enough memory",
    "unable to allocate",
    "cannot allocate memory",
    "paging file is too small",
    "bad allocation",
)

TOO_LARGE = (
    "There is not enough memory to train this model with pictures of {width} x {height}. "
    "Use smaller pictures (Picture size on the Camera page), a smaller inspection region, or another model."
)


def is_out_of_memory(error: BaseException | None) -> bool:
    """Return whether ``error``, or an error it followed from, says that memory ran out."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError":
            return True
        if any(sign in str(error).casefold() for sign in _SIGNS):
            return True
        error = error.__cause__ or error.__context__
    return False


def training_failure_message(error: BaseException, picture_size: tuple[int, int] | None) -> str:
    """Return the sentence shown when training failed."""
    if picture_size is not None and is_out_of_memory(error):
        return TOO_LARGE.format(width=picture_size[0], height=picture_size[1])
    return "Training failed"
