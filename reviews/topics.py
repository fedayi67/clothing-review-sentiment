"""Find what a review complains about, using word patterns people can read.

The patterns look for complaints ("runs large", "see-through"), not just for a
subject ("size", "fabric"), because happy customers mention those subjects too.
They were written from the training reviews only.
"""

import re

import pandas as pd

BODY = r"(?:arms?|armholes?|arm holes?|sleeves?|shoulders?|chest|bust|waist|waistband|hips?|thighs?|legs?|neck|neckline|torso|middle|bottom|back|rear)"
BIG_SMALL = r"(?:big|large|small|tight|loose|short|long|wide|narrow|snug|huge|baggy|fitted|roomy|tiny|low|high)"
VERY = r"(?:way |far |much |a bit |a little |bit |little |super |very |really |so |extremely |quite )*"

PATTERNS = {
    "Size and length": [
        rf"\btoo {VERY}{BIG_SMALL}\b",
        rf"\b(?:runs?|ran|running) {VERY}(?:big|large|small|tight|short|long|wide|narrow|huge)\b",
        rf"\b(?:was|is|were|are|it's|fits?|fit) (?:way |super |very |really |so |extremely |just )+{BIG_SMALL}\b(?! quality)",
        rf"\b(?:was|is|were|are|it's) (?:huge|enormous|tight|gigantic|tiny|snug)\b",
        r"\b(?:swimming|drowning|drowned|swam|swallowed)\b",
        r"\b(?:gap(?:s|ed|ing)|gape[sd]?)\b",
        rf"\b{BODY} (?:was|is|were|are) {VERY}{BIG_SMALL}\b",
        r"\b(?:shorter|longer|larger|smaller|bigger|tighter|wider) than\b",
        r"\b(?:couldn't|could not|can't|cannot|barely|wouldn't) (?:even )?(?:get|zip|button|pull|fit|breathe)\b",
        r"\b(?:sizing|size) (?:is|was|seems?) (?:way |very |really |so |completely |totally )*(?:off|wrong|weird|strange|inconsistent)\b",
        r"\b(?:doesn't|does not|didn't|did not|don't|not) fit\b",
        r"\btoo much (?:fabric|material)\b",
        r"\b(?:extra|excess) (?:fabric|material)\b",
    ],
    "Shape and look": [
        r"\bunflattering\b",
        r"\b(?:not|isn't|wasn't|nothing|never|hardly|n't)\b(?: \w+){0,3} flattering\b",
        r"\bbox(?:y|ier)\b",
        r"\b(?:maternity|pregnant|pregnancy)\b",
        r"\b(?:shapeless|frumpy|dowdy|matronly|tent|tents|tented|sack|muumuu|muu muu|potato|balloon\w*|billow\w*|poof\w*|puff\w*|bulky|clown|nightgown|hospital gown|scrubs)\b",
        r"\bno (?:shape|structure|waist definition)\b",
        r"\b(?:made|makes?|making) (?:me|my|you|your|anyone)\b(?: \w+){0,4} (?:look|appear|feel)\b(?: \w+){0,4} (?:big\w*|wide\w*|fat|heav\w*|huge|large\w*|short\w*|old\w*|stumpy|pounds|ridiculous|frumpy)\b",
        r"\b(?:weird|odd|strange|awkward|terrible|awful|horrible|bad)(?:ly)? (?:cut|shape|shaped|fit|fitting|design|length|proportion\w*)\b",
        r"\b(?:cut|shape|fit|design|proportions?|length) (?:is|was|are|were) (?:\w+ ){0,2}(?:weird|odd|strange|awkward|terrible|awful|horrible|off|wrong|bad)\b",
        r"\b(?:lay|laid|lays|hang|hangs|hung|sit|sits|sat) (?:\w+ ){0,2}(?:weird|odd|strange|awkward|funny|wrong)\w*\b",
        r"\b(?:didn't|did not|doesn't|does not) (?:\w+ )?(?:lay|hang|drape|sit)\b",
    ],
    "Fabric and comfort": [
        r"\b(?:itch\w*|scratch\w*|stiff|coarse|rough|uncomfortable|irritat\w*|prickly|clingy|cling|clung|staticky?|suffocating)\b",
        r"\b(?:see[- ]?through|sheer|sheerer|transparent)\b",
        r"\b(?:too|very|so|super|extremely|really|paper|incredibly|quite|tissue) (?:\w+ )?(?:thin|thick|heavy|flimsy)\b",
        r"\b(?:thin|flimsy|cheap|synthetic|scratchy|heavy|stiff|thick) (?:\w+ )?(?:fabric|material|knit|cotton|polyester|lining)\b",
        r"\b(?:fabric|material|knit|cotton|lining|sweater|lace) (?:is|was|feels?|felt|seems?|seemed) (?:\w+ ){0,2}(?:thin|cheap|thick|heavy|flimsy|rough|stiff|scratchy|itchy|awful|terrible|horrible|weird|strange)\b",
        r"\bflimsy\b",
        r"\b(?:not|isn't|wasn't|n't) (?:\w+ )?(?:soft|comfortable|comfy)\b",
        r"\bfe(?:els?|lt) (?:\w+ ){0,2}(?:like )?(?:plastic|polyester|cardboard|burlap|cheap)\b",
    ],
    "Quality and wear": [
        r"\b(?:poor|bad|low|terrible|horrible|awful|lousy|inferior|cheap) (?:\w+ )?(?:quality|construction|workmanship)\b",
        r"\b(?:poorly|badly|cheaply) (?:made|constructed|sewn|cut|finished)\b",
        r"\bquality (?:\w+ ){0,3}(?:poor|bad|terrible|awful|horrible|lacking|disappoint\w*|not|isn't|wasn't)\b",
        r"\b(?:fell|falls?|falling|came|coming|comes) (?:apart|undone|unraveled|off)\b",
        r"\b(?:ripped|rip|torn|tore|tear|hole|holes|snag\w*|unravel\w*|fray\w*|pill|pills|pilled|pilling|shrank|shrunk|shrink\w*|shredd?\w*|split|faded|bled|stain\w*|disintegrat\w*|broke|broken|defect\w*|damaged)\b",
        r"\blook(?:s|ed)? (?:\w+ ){0,2}cheap\b",
        r"\bcheap(?:ly)?[- ]looking\b",
        r"\b(?:loose|hanging) threads?\b",
        r"\b(?:after|in) (?:just )?(?:one|the first|a single|1) (?:wash|wear)\w*\b",
    ],
    "Not like the picture": [
        r"\b(?:nothing|not|isn't|wasn't|didn't look|doesn't look|n't)(?: \w+){0,4} (?:like|as)(?: \w+){0,4} (?:pictured?|pictures|photos?|shown|model|online|website|image)\b",
        r"\bthan (?:\w+ ){0,4}(?:pictured?|pictures|photos?|shown|online|website|appears?|image)\b",
        r"\b(?:pictures?|photos?|image) (?:\w+ ){0,3}(?:misleading|deceiving|deceptive|inaccurate|not)\b",
        r"\bnot as (?:shown|pictured|described|advertised|expected)\b",
        r"\bmis(?:leading|represent\w*)\b",
        r"\b(?:look\w*|cute|beautiful|gorgeous|great|stunning|fabulous) (?:\w+ ){0,3}(?:on the model|online|in the (?:picture|photo)s?|on the website)\b[^.!?]*\b(?:but|however|unfortunately)\b",
        r"\b(?:colou?rs?) (?:\w+ ){0,4}(?:off|different|wrong|dull|drab|washed out|not)\b",
        r"\bin (?:person|real life|reality)\b[^.!?]*\b(?:not|n't|dull|drab|cheap|disappoint\w*|different|just|darker|lighter)\b",
    ],
    "Price": [
        r"\b(?:over ?priced|over-priced|pricey|expensive)\b",
        r"\b(?:not|isn't|wasn't|n't|never)(?: \w+){0,3} worth\b",
        r"\bfor (?:the|this|that) price\b",
        r"\b(?:price tag|price point|full price|the price|waste of money|the money|the cost)\b",
    ],
}

COMPILED = {
    topic: re.compile("|".join(patterns), re.IGNORECASE)
    for topic, patterns in PATTERNS.items()
}
TOPICS = list(PATTERNS)


def find_topics(text):
    """Return {topic: the words that matched} for one review."""
    text = text.replace("\u2019", "'")
    found = {topic: rule.search(text) for topic, rule in COMPILED.items()}
    return {topic: match.group(0) for topic, match in found.items() if match}


def topic_table(texts):
    """One row per review and one True/False column per topic."""
    rows = [[topic in found for topic in TOPICS] for found in map(find_topics, texts)]
    return pd.DataFrame(rows, columns=TOPICS, index=getattr(texts, "index", None))


def complaint_rates(reviews):
    """Share of negative and positive reviews that mention each topic.

    'times_more' separates real complaints from things everybody mentions.
    """
    rated = reviews[reviews["negative"].notna()]
    topics = topic_table(rated["text"])
    negative = topics[(rated["negative"] == 1).to_numpy()]
    positive = topics[(rated["negative"] == 0).to_numpy()]
    table = pd.DataFrame(
        {
            "negative_reviews": negative.mean(),
            "positive_reviews": positive.mean(),
            "count_negative": negative.sum(),
        }
    )
    table["times_more"] = table["negative_reviews"] / table["positive_reviews"]
    return table.sort_values("negative_reviews", ascending=False)
