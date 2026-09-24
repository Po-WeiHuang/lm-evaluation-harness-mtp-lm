import re
import sys
import unicodedata

from lm_eval.api.filter import Filter
from lm_eval.api.registry import register_filter


@register_filter("regex")
class RegexFilter(Filter):
    """A filter that extracts values from text using regex pattern matching.

    This filter applies a regex pattern to each model response and extracts matched values.
    If no match is found, returns a fallback value. Useful for extracting structured data
    (like numbers) from unstructured model outputs.
    """

    def __init__(
        self,
        regex_pattern: str = r"#### (\-?[0-9\.\,]+)",
        group_select: int = 0,
        fallback: str = "[invalid]",
    ) -> None:
        """
        pass a string `regex` to run `re.compile(r"regex")` on.
        `fallback` defines the output returned if no matches for the regex are located.
        """
        self.regex_pattern = regex_pattern
        self.regex = re.compile(regex_pattern)
        self.group_select = group_select
        self.fallback = fallback

    def apply(self, resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
        # here, we assume we have a list, in which each element is
        # a list of model responses for some particular input/target pair.
        # so we process each of these (same input/target response sets)
        # independently (and keep them a list.)
        def filter_set(inst):
            filtered = []
            for resp in inst:
                if not isinstance(resp, str):
                    resp = ""
                match = self.regex.findall(resp)
                if match:
                    match = match[self.group_select]
                    if isinstance(match, tuple):
                        match = [m for m in match if m]
                        if match:
                            match = match[0]
                        else:
                            match = self.fallback
                    match = match.strip()
                else:
                    match = self.fallback
                filtered.append(match)
            return filtered

        filtered_resps = list(map(lambda x: filter_set(x), resps))
        return filtered_resps


@register_filter("regex_pos")
class POSFilter(Filter):
    """ """

    def __init__(
        self,
        regex_pattern: str = r"\['(.*?)'\]",
        group_select=0,
        fallback=None,
    ) -> None:
        """
        pass a string `regex` to run `re.compile(r"regex")` on.
        `fallback` defines the output returned if no matches for the regex are located.
        """
        if fallback is None:
            fallback = ["invalid"]
        self.regex_pattern = regex_pattern
        self.regex = re.compile(regex_pattern)
        self.group_select = group_select
        self.fallback = fallback

    def apply(self, resps, docs):
        def extract_tagged_tokens(text):
            # Extract tagged tokens list from text input using regex
            tokens = re.findall(r"\('([^']*)', '([^']*)'\)", text)
            return [(token, pos) for token, pos in tokens]

        def extract_pos_tags(result):
            pos_tags = []
            if isinstance(result, str):
                result = extract_tagged_tokens(result)
            pos_tags.extend(pos for _, pos in result)
            return pos_tags if pos_tags else self.fallback

        def filter_set(inst):
            filtered = []
            for resp in inst:
                match = extract_pos_tags(resp)
                filtered.append(match)
            return filtered

        filtered_resps = map(lambda x: filter_set(x), resps)

        return filtered_resps


@register_filter("remove_whitespace")
class WhitespaceFilter(Filter):
    """Filters out leading and trailing whitespace from responses."""

    def apply(self, resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
        def filter_set(inst):
            filtered_resp = []
            for resp in inst:
                resp = resp.strip()
                filtered_resp.append(resp)
            return filtered_resp

        filtered_resps = [filter_set(resp) for resp in resps]

        return filtered_resps


@register_filter("multi_choice_regex")
class MultiChoiceRegexFilter(RegexFilter):
    """
    A filter used to extract a model's answer on multiple choice questions with
    letter answers. assumes each document has a "choices" field
    containing the list of answer choices and that the answer label symbols
    are of the form (A), (B), (C), ... or A, B, C.
    """

    def __init__(
        self,
        regex_pattern: str = r"#### (\-?[0-9\.\,]+)",
        group_select=0,
        fallback: str = "[invalid]",
        ignore_case=False,
        ignore_punctuation=False,
        regexes_to_ignore=None,
    ) -> None:
        """
        regex_pattern: The basic regex pattern to use. If fails to match, we will use the customized match procedure
                        - step 1 : We parse the choices between ([A-Z])s then try to find these choices in the response.
                        - step 2 : We parse the choice with regex: r's*([A-?])', where ? varies by number of choices.
        group_select: Selects the (group_select)th match from the findall result.
        ignore_case: Ignores the case during step 1 matching
        ignore_punctuation: Remove the punctuation during step 1 matching
        regexes_to_ignore: Remove these regexes during step 1 matching
        """
        super().__init__(regex_pattern, group_select, fallback)
        self.ignore_case = ignore_case
        self.ignore_punctuation = ignore_punctuation
        self.regexes_to_ignore = regexes_to_ignore

    def apply(self, resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
        # here, we assume we have a list, in which each element is
        # a list of model responses for some particular input/target pair.
        # so we process each of these (same input/target response sets)
        # independently (and keep them a list.)

        def find_match(regex, resp, convert_dict={}):
            if not isinstance(resp, str):
                resp = ""
            match = regex.findall(resp)
            if match:
                match = match[self.group_select]
                if isinstance(match, tuple):
                    match = [m for m in match if m][0]
                match = match.strip()
                if match and match in convert_dict:
                    match = convert_dict[match]
            return match

        punct_tbl = dict.fromkeys(
            i
            for i in range(sys.maxunicode)
            if unicodedata.category(chr(i)).startswith("P")
        )

        def filter_ignores(st):
            if self.regexes_to_ignore is not None:
                for s in self.regexes_to_ignore:
                    st = re.sub(s, "", st)

            if self.ignore_case:
                st = st.lower()

            if self.ignore_punctuation:
                # https://stackoverflow.com/a/266162
                st = st.translate(punct_tbl)
            return st

        filtered_resps = []

        for r, doc in zip(resps, docs):
            fallback_regexes = []
            choice_to_alpha = {}
            next_alpha = "A"

            without_paren_fallback_regexes = []
            without_paren_to_target = {}

            choices = doc["choices"]
            for c in choices:
                m = filter_ignores(c.strip())
                fallback_regexes.append(f"{re.escape(m)}")
                choice_to_alpha[m] = f"({next_alpha})"

                without_paren_fallback_regexes.append(next_alpha)
                without_paren_to_target[next_alpha] = f"({next_alpha})"

                next_alpha = chr(ord(next_alpha) + 1)
            fallback_regex = re.compile("|".join(fallback_regexes))
            without_paren_fallback_regex = "|".join(without_paren_fallback_regexes)
            without_paren_fallback_regex = re.compile(
                rf":[\s]*({without_paren_fallback_regex})"
            )

            filtered = []
            for resp in r:
                match = find_match(self.regex, resp)
                if not match:
                    match = find_match(
                        fallback_regex, filter_ignores(resp), choice_to_alpha
                    )
                    if not match:
                        match = find_match(
                            without_paren_fallback_regex, resp, without_paren_to_target
                        )
                if not match:
                    match = self.fallback
                filtered.append(match)
            filtered_resps.append(filtered)

        return filtered_resps


@register_filter("regex_all")
class RegexAllFilter(Filter):
    """`regex`, but forwarding every match instead of picking one.

    `RegexFilter` reduces each response to a single extraction chosen by
    `group_select` -- `-1` for the last one, which is what flexible-extract does.
    This keeps them all, in order of appearance, and hands the list on as the
    filtered response. `exact_match` scores the document correct when any
    candidate in that list matches the gold answer, so the filter itself never
    needs the gold: the only thing separating it from flexible-extract is how
    many candidates it forwards.

    Group handling mirrors `RegexFilter`: with capture groups, each match
    contributes its first non-empty group, so a pattern behaves the same here as
    it does there.
    """

    def __init__(
        self,
        regex_pattern: str = r"#### (\-?[0-9\.\,]+)",
        fallback: str = "[invalid]",
    ) -> None:
        self.regex_pattern = regex_pattern
        self.regex = re.compile(regex_pattern)
        self.fallback = fallback

    def apply(self, resps: list[list[str]], docs: list[dict]) -> list[list[list[str]]]:
        def filter_set(inst):
            filtered = []
            for resp in inst:
                if not isinstance(resp, str):
                    resp = ""
                candidates = []
                for match in self.regex.findall(resp):
                    if isinstance(match, tuple):
                        groups = [m for m in match if m]
                        if not groups:
                            continue
                        match = groups[0]
                    candidates.append(match.strip())
                filtered.append(candidates or [self.fallback])
            return filtered

        return [filter_set(inst) for inst in resps]


@register_filter("answer_span")
class AnswerSpanFilter(Filter):
    """The model's final answer, rather than merely its last number.

    `regex` with `group_select: -1` -- flexible-extract -- keeps the last
    number-like span, which loses whenever the generation signs off by restating
    the question: "James responds to 320 emails in a 5-day work week" keeps 5.
    This keeps the last span of the *concluding sentence* that was not already a
    number in the question, i.e. 320, and falls back in order to the last span of
    that sentence, then to the last span overall.

    The concluding sentence is only trusted when the generation actually finished
    one. A generation cut off mid-sentence has no conclusion to read, so it
    degrades to plain last-span behaviour; without that guard the rule loses about
    as much as it gains once generations start degrading.

    Both halves are needed: restricting to the final sentence alone changes almost
    nothing (the last span is usually there anyway), but it is what stops the
    not-in-the-question test from reaching back into the working and picking up a
    stray intermediate.

    Measured over nine checkpoint x k cells of gsm8k_cot_singleshot, this never
    raised the rate at which the extracted span coincidentally equals some *other*
    document's answer, and recovered 1-40 documents per cell against 1-5 lost.
    """

    _SENTENCE_END = re.compile(r"[.!?%]\s*$")
    _SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

    def __init__(
        self,
        regex_pattern: str = r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
        fallback: str = "[invalid]",
        question_key: str = "question",
    ) -> None:
        self.regex_pattern = regex_pattern
        self.regex = re.compile(regex_pattern)
        self.fallback = fallback
        self.question_key = question_key

    @staticmethod
    def _key(span: str) -> str:
        """Compare spans the way the metric will: $40,000. and 40000 are one number."""
        s = span.replace(",", "").replace("$", "")
        s = re.sub(r"\.$", "", s)
        return re.sub(r"\.0*$", "", s).lower()

    def _spans(self, resp: str) -> list[tuple[str, int]]:
        return [(m.group(0).strip(), m.start()) for m in self.regex.finditer(resp)]

    def apply(self, resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
        filtered_resps = []
        for inst_resps, doc in zip(resps, docs):
            asked = {
                self._key(t)
                for t, _ in self._spans(str(doc.get(self.question_key, "")))
            }
            filtered = []
            for resp in inst_resps:
                if not isinstance(resp, str):
                    resp = ""
                spans = self._spans(resp)
                if not spans:
                    filtered.append(self.fallback)
                    continue
                if not self._SENTENCE_END.search(resp):
                    filtered.append(spans[-1][0])       # no conclusion to trust
                    continue
                breaks = list(self._SENTENCE_SPLIT.finditer(resp.strip()))
                cut = breaks[-1].end() if breaks else 0
                final = [x for x in spans if x[1] >= cut]
                novel = [x for x in final if self._key(x[0]) not in asked]
                filtered.append((novel or final or spans)[-1][0])
            filtered_resps.append(filtered)
        return filtered_resps
