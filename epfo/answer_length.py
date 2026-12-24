"""Choose a brief or detailed answer from the wording of the question.

Rules rather than a model call: a call would spend the shared token allowance before the answer starts.
A detailed answer costs up to twice as many tokens, so anything unclear stays brief.
"""

import re

_ASKS_BRIEF = re.compile(
    r'\b(?:brief(?:ly)?|in short|short answer|summar(?:y|ise|ize)|one[- ]line|(?:in|within) (?:one|two|a few) (?:lines?|sentences?|words)'
    r'|yes or no|just tell)\b|संक्षे|एक (?:पंक्ति|वाक्य)',
    re.I,
)
_ASKS_DETAIL = re.compile(
    r'\b(?:in detail|detailed|explain|elaborate|step[- ]by[- ]step|comprehensive(?:ly)?|in depth)\b'
    r'|विस्तार|समझा|चरणबद्ध',
    re.I,
)
# Comparisons and histories need more than one fact, however the question starts.
_SEVERAL_FACTS = re.compile(
    r'\b(?:differences?|differ|compare[ds]?|comparison|versus|vs|history|evolution|timeline'
    r'|(?:what|how).{0,40}\bchanged?|before and after)\b|अंतर|तुलना|इतिहास',
    re.I,
)
# One fact: yes or no, a person, a date, a number.
_ONE_FACT = re.compile(
    r'^\W*(?:is|are|was|were|can|could|may|must|do|does|did|has|have|will|should|who|whom|whose|when|where|which'
    r'|(?:by|on|from|under|up ?to|till|for|in) (?:what|which|whom)|how (?:much|many|often|long|old|soon))\b|^\W*क्या\s',
    re.I,
)
_PROCEDURE = re.compile(
    r'\bhow\s+(?:to|do|does|can|should|is|are|will)\b|\b(?:procedures?|process|steps?|workflow|checklist)\b'
    r'|\bwhat are\b|\b(?:duties|responsibilities|conditions|requirements|documents required|eligibility|consequences)\b'
    r'|\b(?:kaise|prakriya)\b|कैसे|प्रक्रिया|चरण|शर्तें|दस्तावेज|कर्तव्य',
    re.I,
)


def choose_length(question):
    """'brief' or 'detailed'. What the reader asks for in words comes first."""
    if _ASKS_BRIEF.search(question):
        return 'brief'
    if _ASKS_DETAIL.search(question) or _SEVERAL_FACTS.search(question):
        return 'detailed'
    # Each sentence is judged by its own opening: "Is it allowed? How do I apply?" asks for a procedure.
    for part in re.split(r'[?।\n]+', question):
        if part.strip() and not _ONE_FACT.search(part) and _PROCEDURE.search(part):
            return 'detailed'
    return 'brief'
