from dataclasses import dataclass, fields, replace
from math import isfinite
from numbers import Real


@dataclass(slots=True)
class SamplingParams:
    """Decoding parameters; do_sample=False uses greedy/beam search, do_sample=True uses sampling.

    Every field defaults to None, meaning "use the checkpoint's
    generation_config.json"; the engine fills those in when it admits a request,
    so set only what you want to override.
    """

    max_tokens: int | None = None
    num_beams: int | None = None
    do_sample: bool | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    eos_token_id: int | list[int] | None = None  # []: never stop
    length_penalty: float | None = None
    no_repeat_ngram_size: int | None = None
    min_length: int | None = None
    forced_bos_token_id: int | None = None
    forced_eos_token_id: int | list[int] | None = None
    suppress_tokens: list[int] | None = None
    begin_suppress_tokens: list[int] | None = None
    early_stopping: bool | None = None

    def __post_init__(self) -> None:
        # Like vLLM: temperature 0 means greedy. Runs again when with_defaults
        # merges in a checkpoint's do_sample=True.
        if (
            self.do_sample is True
            and _is_number(self.temperature)
            and self.temperature == 0
        ):
            self.do_sample = False
        self.validate()

    def validate(self) -> None:
        for name, minimum in (
            ("max_tokens", 1),
            ("num_beams", 1),
            ("no_repeat_ngram_size", 0),
            ("min_length", 0),
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.repetition_penalty is not None and (
            not _is_number(self.repetition_penalty) or self.repetition_penalty <= 0
        ):
            raise ValueError("repetition_penalty must be a positive finite number")
        # Like transformers, ignore sampling fields unless sampling: greedy
        # checkpoints often ship e.g. temperature=0.0.
        if self.do_sample is True:
            # top_k <= 0 turns top_k off (vLLM uses -1, HF uses 0).
            if self.top_k is not None and type(self.top_k) is not int:
                raise ValueError("top_k must be an integer")
            if self.temperature is not None and (
                not _is_number(self.temperature) or self.temperature <= 0
            ):
                raise ValueError("temperature must be a positive finite number")
            for name in ("top_p", "min_p"):
                value = getattr(self, name)
                if value is not None and (not _is_number(value) or not 0 <= value <= 1):
                    raise ValueError(f"{name} must be a finite number in [0, 1]")
        if self.length_penalty is not None and not _is_number(self.length_penalty):
            raise ValueError("length_penalty must be a finite number")
        for name in ("early_stopping", "do_sample"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{name} must be True or False")
        # Token ids: single id, id or list, or list only.
        if self.forced_bos_token_id is not None and not _is_id(
            self.forced_bos_token_id
        ):
            raise ValueError("forced_bos_token_id must be a single token ID")
        for name in ("eos_token_id", "forced_eos_token_id"):
            value = getattr(self, name)
            if value is not None and not (_is_id(value) or _is_id_list(value)):
                raise ValueError(f"{name} must be a token ID or a list of token IDs")
        for name in ("suppress_tokens", "begin_suppress_tokens"):
            value = getattr(self, name)
            if value is not None and not _is_id_list(value):
                raise ValueError(f"{name} must be a list of token IDs")
        # Mirror transformers' GenerationConfig.validate(): forced tokens cannot
        # all be suppressed (otherwise every logit becomes -inf on that step).
        if self.suppress_tokens is not None:
            suppressed = set(self.suppress_tokens)
            for name in ("forced_bos_token_id", "forced_eos_token_id"):
                value = getattr(self, name)
                if value is None:
                    continue
                forced = {value} if isinstance(value, int) else set(value)
                if forced and forced <= suppressed:
                    raise ValueError(
                        f"{name} ({value}) cannot be a subset of suppress_tokens"
                    )

    def with_defaults(self, default: "SamplingParams") -> "SamplingParams":
        """Like transformers' generate(): a copy whose None fields take default's values."""
        return replace(
            self,
            **{
                f.name: getattr(default, f.name)
                for f in fields(self)
                if getattr(self, f.name) is None
            },
        )

    def eos_ids(self) -> set[int]:
        if self.eos_token_id is None:
            return set()
        return (
            {self.eos_token_id}
            if isinstance(self.eos_token_id, int)
            else set(self.eos_token_id)
        )

    @classmethod
    def from_generation_config(
        cls,
        config,
        eos_token_id: int | list[int] | None = None,
        decoder_prompt_len: int = 1,
    ) -> "SamplingParams":
        val = lambda x, default: default if x is None else x
        max_tokens = val(
            config.max_new_tokens,
            config.max_length - decoder_prompt_len
            if config.max_length is not None
            else 64,
        )

        return cls(
            max_tokens=max_tokens,
            num_beams=val(config.num_beams, 1),
            do_sample=config.do_sample is True,
            temperature=val(config.temperature, 1.0),
            top_k=val(config.top_k, 50),
            top_p=val(config.top_p, 1.0),
            min_p=val(config.min_p, 0.0),
            repetition_penalty=val(config.repetition_penalty, 1.0),
            length_penalty=val(config.length_penalty, 1.0),
            no_repeat_ngram_size=val(config.no_repeat_ngram_size, 0),
            min_length=val(config.min_length, 0),
            eos_token_id=val(config.eos_token_id, eos_token_id),
            forced_bos_token_id=config.forced_bos_token_id,
            forced_eos_token_id=config.forced_eos_token_id,
            suppress_tokens=list(config.suppress_tokens)
            if config.suppress_tokens is not None
            else None,
            begin_suppress_tokens=list(config.begin_suppress_tokens)
            if config.begin_suppress_tokens is not None
            else None,
            # shortcut: transformers' "never" is treated as False (the length
            # heuristic); add it if a checkpoint needs it.
            early_stopping=config.early_stopping is True,
        )


def _is_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)


def _is_id(value) -> bool:
    return type(value) is int and value >= 0


def _is_id_list(value) -> bool:
    return isinstance(value, list) and all(_is_id(token) for token in value)
