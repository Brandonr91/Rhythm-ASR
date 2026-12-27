"""Zero-dependency live overlay word highlight classifiers (Entities, Bionic Nouns, Keywords).

All three modes are independently toggleable and stackable with strict priority:
  keyword > entity > noun

Designed for < 0.1 ms per caption line on the Qt UI thread with zero external
dependencies, zero VRAM, and an anti-flicker trailing-word guard for live speech.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rhythm_asr.text.search_keywords import KeywordWatchMatcher
    from rhythm_asr.text.vocab import CustomVocabRules


@dataclass(frozen=True, slots=True)
class HighlightSpan:
    start: int
    end: int
    kind: str  # "keyword" | "entity" | "noun"


_TOKEN_RE = re.compile(
    r"[A-Za-z0-9\u00c0-\u024f\u0590-\u05ff]+(?:['\u2019-][A-Za-z0-9\u00c0-\u024f\u0590-\u05ff]+)*"
)
_NUMBER_ENTITY_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:[$\u20ac\u00a3\u20aa]\s*\d+(?:,\d+)*(?:\.\d+)?[kmbt]?|"
    r"\d+(?:,\d+)*(?:\.\d+)?(?:%|st|nd|rd|th|ms|s|m|km|gb|mb|tb|hz|khz|mhz|ghz|[kmbt])?)"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b")
_SENT_START_PUNCT_RE = re.compile(r"[.!?][\"'\)\]]*\s*$")
_TRAIL_PUNCT_RE = re.compile(r"^\s*[,.;:!?]")

_NON_ACRONYMS = frozenset({"OK", "OH", "AH", "UH", "UM", "ER", "HM", "MM", "NO", "SO", "GO", "DO", "TO", "IN", "ON", "AT", "BY", "UP", "OR", "IF", "AS", "OF", "AN", "BE", "IS", "IT", "WE", "HE", "ME", "MY", "US"})

_ENTITY_CONNECTORS = frozenset({"of", "the", "de", "la", "del", "van", "von", "al", "bin", "ibn", "for"})
_MULTIWORD_ENTITY_STARTERS = frozenset(
    {"new", "old", "first", "second", "third", "great", "big", "small", "long", "short", "high", "low", "good", "main", "major"}
)

_SENT_START_SKIP_CAP = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "there", "here", "where", "when", "while",
        "why", "what", "which", "who", "whom", "whose", "how", "if", "unless", "until", "since",
        "because", "although", "though", "however", "therefore", "moreover", "furthermore", "meanwhile",
        "instead", "otherwise", "still", "yet", "so", "and", "but", "or", "nor", "for", "with", "without",
        "from", "into", "onto", "over", "under", "through", "between", "among", "against", "during",
        "after", "before", "about", "around", "above", "below", "near", "across", "along", "behind",
        "beyond", "within", "toward", "towards", "upon", "in", "on", "at", "by", "to", "of", "as",
        "i", "i'm", "i've", "i'll", "i'd", "you", "you're", "you've", "you'll", "you'd", "we", "we're",
        "we've", "we'll", "we'd", "they", "they're", "they've", "they'll", "they'd", "he", "he's",
        "he'll", "he'd", "she", "she's", "she'll", "she'd", "it", "it's", "it'll", "its", "my", "your",
        "his", "her", "our", "their", "one", "some", "any", "every", "each", "all", "both", "many",
        "much", "more", "most", "few", "several", "other", "another", "such", "no", "not", "none",
        "neither", "either", "yes", "yeah", "yep", "nope", "well", "now", "then", "just", "only",
        "even", "also", "too", "very", "really", "actually", "basically", "obviously", "clearly",
        "literally", "probably", "maybe", "perhaps", "certainly", "definitely", "suddenly", "finally",
        "first", "second", "third", "next", "last", "again", "already", "always", "never", "often",
        "sometimes", "usually", "today", "tomorrow", "yesterday", "tonight", "please", "thank", "thanks",
        "sorry", "excuse", "hello", "hey", "hi", "okay", "ok", "right", "sure", "good", "great",
        "fine", "true", "false", "new", "old", "big", "small", "long", "short", "high", "low",
        "is", "are", "was", "were", "be", "been", "being", "am", "have", "has", "had", "do", "does",
        "did", "don't", "doesn't", "didn't", "will", "would", "can", "could", "shall", "should",
        "may", "might", "must", "won't", "wouldn't", "can't", "couldn't", "shouldn't", "isn't",
        "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "let", "let's", "look", "see",
        "say", "said", "think", "know", "want", "need", "make", "take", "give", "get", "go", "going",
        "come", "coming", "keep", "put", "set", "turn", "allow", "increase", "stop", "start", "wait",
        "remember", "imagine", "consider", "suppose", "assume", "joined", "speaking", "speaker",
        "percent", "less", "better", "worse", "different", "important", "possible", "likely", "unlikely",
    }
)

_DETERMINERS_AND_PREPS = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our",
        "their", "some", "any", "every", "each", "no", "another", "many", "several", "few", "both",
        "such", "whose", "in", "on", "at", "of", "for", "with", "from", "into", "onto", "over",
        "under", "through", "between", "among", "against", "during", "without", "within", "about",
        "around", "behind", "beyond", "near", "toward", "towards", "across", "along", "despite",
        "per", "via", "underneath", "amid", "amidst", "beside", "besides",
    }
)

_MODALS_AND_AUX = frozenset(
    {
        "will", "would", "can", "could", "shall", "should", "may", "might", "must",
        "do", "does", "did", "don't", "doesn't", "didn't", "won't", "wouldn't",
        "can't", "couldn't", "shouldn't", "mustn't", "let's", "gonna", "wanna", "gotta",
    }
)

_BE_VERBS = frozenset(
    {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "i'm", "you're", "we're", "they're", "he's", "she's", "it's", "that's", "there's", "what's",
        "isn't", "aren't", "wasn't", "weren't",
    }
)

_SUBJECT_PRONOUNS = frozenset({"he", "she", "it", "who", "that", "which", "this", "everyone", "someone", "nobody", "anybody"})

_LY_NOUNS = frozenset(
    {
        "family", "ally", "rally", "belly", "jelly", "supply", "reply", "monopoly",
        "assembly", "italy", "july", "butterfly", "firefly", "folly", "lily", "bully", "homily",
    }
)

# High-frequency closed-class words, adverbs, pure adjectives, and common verbs excluded from noun tagging
_NON_NOUN_WORDS = frozenset(
    {
        # Pronouns, determiners, quantifiers, conjunctions, prepositions
        "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "yourselves",
        "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "we", "us", "our", "ours", "ourselves", "they", "them", "their", "theirs", "themselves",
        "who", "whom", "whose", "which", "what", "that", "this", "these", "those",
        "a", "an", "the", "some", "any", "no", "none", "every", "each", "either", "neither",
        "all", "both", "half", "many", "much", "more", "most", "few", "fewer", "fewest",
        "several", "enough", "other", "another", "such", "own", "same", "else",
        "someone", "somebody", "something", "anyone", "anybody", "anything",
        "everyone", "everybody", "everything", "nobody", "nothing", "nowhere", "somewhere", "anywhere",
        "and", "or", "but", "nor", "so", "yet", "for", "if", "unless", "until", "while", "when",
        "whenever", "where", "wherever", "why", "how", "because", "since", "although", "though",
        "whether", "than", "as", "like", "whereas", "thereby", "therefore", "however", "moreover",
        "furthermore", "meanwhile", "instead", "otherwise", "nonetheless", "nevertheless",
        "in", "on", "at", "to", "of", "by", "from", "with", "without", "into", "onto", "upon",
        "over", "under", "above", "below", "beneath", "underneath", "through", "throughout",
        "between", "among", "amongst", "against", "during", "before", "after", "about", "around",
        "behind", "beside", "besides", "beyond", "near", "toward", "towards", "across", "along",
        "within", "outside", "inside", "despite", "except", "per", "via", "off", "out", "up", "down",
        # Contractions & auxiliaries / modals
        "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "done",
        "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "i'm", "i've", "i'll", "i'd", "you're", "you've", "you'll", "you'd",
        "he's", "he'll", "he'd", "she's", "she'll", "she'd", "it's", "it'll",
        "we're", "we've", "we'll", "we'd", "they're", "they've", "they'll", "they'd",
        "that's", "there's", "here's", "what's", "who's", "where's", "when's", "how's", "let's",
        "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "cannot", "couldn't",
        "shouldn't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't", "ain't",
        "gonna", "wanna", "gotta", "kinda", "sorta",
        # Adverbs, interjections, discourse markers
        "not", "never", "always", "often", "sometimes", "usually", "rarely", "seldom", "ever",
        "already", "still", "yet", "again", "once", "twice", "soon", "now", "then", "later",
        "ago", "here", "there", "everywhere", "away", "back", "forward", "together", "apart",
        "very", "too", "quite", "rather", "pretty", "really", "truly", "almost", "nearly",
        "just", "only", "even", "also", "well", "maybe", "perhaps", "probably", "actually",
        "basically", "literally", "obviously", "clearly", "simply", "especially", "particularly",
        "yes", "yeah", "yep", "nope", "okay", "ok", "uh", "um", "er", "ah", "oh", "hm", "hmm",
        "please", "sorry", "hello", "hey", "hi", "bye", "wow", "whoa",
        # High-frequency pure verbs & verb forms
        "say", "says", "said", "saying", "tell", "tells", "told", "telling",
        "get", "gets", "got", "gotten", "getting", "make", "makes", "made", "making",
        "go", "goes", "went", "gone", "going", "come", "comes", "came", "coming",
        "take", "takes", "took", "taken", "taking", "give", "gives", "gave", "given", "giving",
        "know", "knows", "knew", "known", "knowing", "think", "thinks", "thought", "thinking",
        "see", "sees", "saw", "seen", "seeing", "look", "looks", "looked", "looking",
        "want", "wants", "wanted", "wanting", "need", "needs", "needed", "needing",
        "use", "uses", "used", "using", "find", "finds", "found", "finding",
        "put", "puts", "putting", "keep", "keeps", "kept", "keeping",
        "let", "lets", "letting", "begin", "begins", "began", "begun", "beginning",
        "seem", "seems", "seemed", "seeming", "become", "becomes", "became", "becoming",
        "leave", "leaves", "left", "leaving", "bring", "brings", "brought", "bringing",
        "happen", "happens", "happened", "happening", "write", "writes", "wrote", "written", "writing",
        "provide", "provides", "provided", "providing", "sit", "sits", "sat", "sitting",
        "stand", "stands", "stood", "standing", "lose", "loses", "lost", "losing",
        "pay", "pays", "paid", "paying", "meet", "meets", "met", "meeting",
        "include", "includes", "included", "including", "continue", "continues", "continued", "continuing",
        "set", "sets", "setting", "learn", "learns", "learned", "learning",
        "understand", "understands", "understood", "watch", "watches", "watched", "watching",
        "follow", "follows", "followed", "following", "stop", "stops", "stopped", "stopping",
        "create", "creates", "created", "creating", "speak", "speaks", "spoke", "spoken", "speaking",
        "read", "reads", "reading", "allow", "allows", "allowed", "allowing",
        "add", "adds", "added", "adding", "spend", "spends", "spent", "spending",
        "grow", "grows", "grew", "grown", "growing", "open", "opens", "opened", "opening",
        "walk", "walks", "walked", "walking", "win", "wins", "won", "winning",
        "offer", "offers", "offered", "offering", "remember", "remembers", "remembered",
        "consider", "considers", "considered", "appear", "appears", "appeared",
        "buy", "buys", "bought", "buying", "wait", "waits", "waiting", "serve", "serves", "served", "serving",
        "die", "dies", "died", "dying", "send", "sends", "sent", "sending",
        "expect", "expects", "expected", "expecting", "build", "builds", "built", "building",
        "stay", "stays", "stayed", "staying", "fall", "falls", "fell", "fallen", "falling",
        "cut", "cuts", "cutting", "reach", "reaches", "reached", "kill", "kills", "killed",
        "remain", "remains", "remained", "suggest", "suggests", "suggested",
        "raise", "raises", "raised", "pass", "passes", "passed", "sell", "sells", "sold", "selling",
        "require", "requires", "required", "decide", "decides", "decided", "pull", "pulls", "pulled",
        "hear", "hears", "heard", "hearing", "feel", "feels", "felt", "feeling",
        "try", "tries", "tried", "trying", "ask", "asks", "asked", "asking",
        "believe", "believes", "believed", "hold", "holds", "held", "holding",
        "mean", "means", "meant", "meaning", "move", "moves", "moved", "moving",
        "live", "lives", "lived", "living", "show", "shows", "showed", "shown", "showing",
        "call", "calls", "called", "calling", "work", "works", "worked", "working",
        "run", "runs", "ran", "running", "help", "helps", "helped", "helping",
        "talk", "talks", "talked", "talking", "turn", "turns", "turned", "turning",
        "start", "starts", "started", "starting", "play", "plays", "played", "playing",
        "exist", "exists", "existed", "depend", "depends", "depended", "agree", "agrees", "agreed",
        "deploy", "deployed", "deploying", "combat", "combating", "expect", "expecting",
        # High-frequency adjectives
        "good", "better", "best", "bad", "worse", "worst", "new", "newer", "newest",
        "old", "older", "oldest", "big", "bigger", "biggest", "small", "smaller", "smallest",
        "large", "larger", "largest", "little", "long", "longer", "longest", "short", "shorter", "shortest",
        "high", "higher", "highest", "low", "lower", "lowest", "great", "greater", "greatest",
        "early", "earlier", "earliest", "late", "later", "latest", "young", "younger", "youngest",
        "important", "different", "public", "possible", "impossible", "able", "unable", "available",
        "sure", "true", "false", "real", "full", "empty", "free", "clear", "certain", "likely", "unlikely",
        "hard", "easy", "strong", "weak", "fast", "slow", "hot", "cold", "warm", "cool", "dark", "light",
        "white", "black", "red", "blue", "green", "yellow", "wide", "wider", "narrow", "deep", "heavy",
        "right", "wrong", "left", "next", "last", "first", "second", "third", "final", "main", "major",
        "minor", "whole", "entire", "total", "single", "double", "simple", "complex", "specific", "general",
        "local", "global", "national", "international", "regional", "economic", "political", "military",
        "social", "financial", "medical", "legal", "technical", "digital", "physical", "natural", "normal",
        "common", "rare", "special", "extra", "extraordinary", "incredible", "amazing", "awesome", "terrible",
        "horrible", "stupid", "smart", "dangerous", "safe", "quiet", "loud", "pure", "clean", "dirty",
        "ready", "busy", "happy", "sad", "angry", "afraid", "alive", "dead", "sick", "healthy", "rich", "poor",
        "cheap", "cheaper", "expensive", "worth", "due", "past", "present", "recent", "current", "modern",
        "ancient", "foreign", "domestic", "private", "personal", "human", "popular", "famous", "renowned",
        "mindful", "careful", "helpful", "useful", "useless", "beautiful", "wonderful", "powerful",
        "successful", "continuous", "previous", "obvious", "serious", "various", "numerous", "massive",
        "active", "passive", "positive", "negative", "effective", "native", "relative", "alternative",
        "elite", "nuclear", "islamic", "american", "israeli", "iranian", "russian", "chinese", "european",
        "less", "least", "whole", "huge", "tiny", "vast", "broad", "sharp", "smooth", "rough", "tight", "loose",
    }
)

_STRONG_NOUN_SUFFIXES = (
    "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism", "ist",
    "ship", "hood", "ology", "graphy", "ture", "dom", "cracy", "metry",
    "nomics", "ware", "scape", "ability", "ibility", "ization", "isation",
)

_ADJ_SUFFIXES = ("ous", "ful", "less", "able", "ible", "ish", "ive", "ary", "ory", "ical", "al", "ic")
_ADJ_NOUN_EXCEPTIONS = frozenset(
    {
        "hospital", "capital", "signal", "animal", "metal", "medal", "pedal", "petal", "canal",
        "journal", "terminal", "material", "mineral", "festival", "arrival", "survival", "revival",
        "approval", "removal", "proposal", "disposal", "trial", "denial", "manual", "ritual",
        "individual", "official", "general", "admiral", "colonel", "marshal", "criminal", "rival",
        "interval", "crystal", "portal", "scandal", "sandal", "vandal", "mammal", "coral", "moral",
        "music", "magic", "logic", "topic", "critic", "clinic", "fabric", "plastic", "traffic",
        "public", "republic", "tactic", "metric", "matrix", "panic", "picnic", "garlic", "attic",
        "memory", "history", "story", "theory", "factory", "victory", "category", "territory",
        "battery", "gallery", "mystery", "library", "salary", "summary", "boundary", "century",
        "diary", "dictionary", "secretary", "military", "sanctuary", "documentary", "vocabulary",
        "executive", "detective", "objective", "perspective", "incentive", "initiative", "narrative",
        "representative", "alternative", "archive", "motive", "olive", "native", "relative",
        "cable", "table", "label", "fable", "stable", "bible", "marble", "pebble", "bubble",
        "rubble", "trouble", "couple", "apple", "sample", "example", "temple", "principle", "people",
        "dish", "fish", "wish", "finish", "polish", "publish", "radish", "skirmish", "parish",
        "campus", "status", "focus", "bonus", "virus", "census", "consensus", "surplus", "radius",
        "genius", "octopus", "cactus", "syllabus", "stimulus", "apparatus", "nexus", "caucus",
    }
)


def extract_vocab_highlight_terms(rules: "CustomVocabRules | None") -> frozenset[str]:
    """Return canonical replacement strings from compiled CustomVocabRules for entity highlighting."""
    mapping = getattr(rules, "_mapping", None) if rules is not None else None
    if not mapping:
        return frozenset()
    terms: set[str] = set()
    for dst in mapping.values():
        s = (dst or "").strip()
        if len(s) >= 2:
            terms.add(s)
    return frozenset(terms)


def _compile_vocab_pattern(vocab_terms: frozenset[str]) -> re.Pattern[str] | None:
    if not vocab_terms:
        return None
    # Longest-first so multi-word domain phrases match before single sub-words
    ordered = sorted(vocab_terms, key=len, reverse=True)[:2048]
    parts = [re.escape(t) for t in ordered if t]
    if not parts:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE)


_VOCAB_PAT_CACHE: dict[frozenset[str], re.Pattern[str] | None] = {}


def _get_vocab_pattern(vocab_terms: frozenset[str] | None) -> re.Pattern[str] | None:
    if not vocab_terms:
        return None
    if vocab_terms in _VOCAB_PAT_CACHE:
        return _VOCAB_PAT_CACHE[vocab_terms]
    pat = _compile_vocab_pattern(vocab_terms)
    if len(_VOCAB_PAT_CACHE) >= 32:
        _VOCAB_PAT_CACHE.clear()
    _VOCAB_PAT_CACHE[vocab_terms] = pat
    return pat


def _find_entity_spans(
    text: str,
    tokens: list[tuple[int, int, str, str, bool]],
    vocab_terms: frozenset[str] | None,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []

    # 1. Numbers, currencies, percentages, ordinals, units
    for m in _NUMBER_ENTITY_RE.finditer(text):
        spans.append((m.start(), m.end()))

    # 2. All-caps acronyms (>= 2 chars, e.g. IRGC, NIST, NATO, AI)
    for m in _ACRONYM_RE.finditer(text):
        tok = m.group(0)
        if tok not in _NON_ACRONYMS:
            spans.append((m.start(), m.end()))

    # 3. Active custom_vocab / vocab_packs canonical terms
    vpat = _get_vocab_pattern(vocab_terms)
    if vpat is not None:
        for m in vpat.finditer(text):
            spans.append((m.start(), m.end()))

    # 4. Proper nouns & multi-word capitalized phrases (e.g. Strait of Hormuz, New York City)
    n = len(tokens)
    i = 0
    while i < n:
        st, en, raw, low, is_sent_start = tokens[i]
        is_cap = bool(raw) and raw[0].isupper() and any(ch.islower() for ch in raw[1:])
        is_camel = any(ch.isupper() for ch in raw[1:]) and any(ch.islower() for ch in raw)
        # Allow a sentence-initial capitalized modifier like "New" or "First" ONLY when immediately
        # followed by another capitalized proper word (e.g. "New York City", "First Republic Bank").
        starts_multiword_entity = False
        if is_cap and is_sent_start and low in _MULTIWORD_ENTITY_STARTERS and (i + 1) < n:
            nst0, _nen0, nraw0, _nlow0, n_sent0 = tokens[i + 1]
            between0 = text[en:nst0]
            if (
                not n_sent0
                and not any(ch in ".!?;:,\n" for ch in between0)
                and bool(nraw0)
                and nraw0[0].isupper()
                and any(ch.islower() for ch in nraw0[1:])
            ):
                starts_multiword_entity = True
        qualifies = (
            is_camel
            or starts_multiword_entity
            or (is_cap and (not is_sent_start or low not in _SENT_START_SKIP_CAP))
        )
        if not qualifies:
            i += 1
            continue

        # Merge contiguous capitalized entity phrase (allowing 1 short connector like "of", "the")
        phrase_end = en
        j = i + 1
        while j < n:
            nst, nen, nraw, nlow, n_sent_start = tokens[j]
            between = text[phrase_end:nst]
            if any(ch in ".!?;:\n" for ch in between):
                break
            n_is_cap = bool(nraw) and nraw[0].isupper() and (
                any(ch.islower() for ch in nraw[1:]) or (len(nraw) >= 2 and nraw.isupper() and nraw not in _NON_ACRONYMS)
            )
            if n_is_cap and not n_sent_start:
                phrase_end = nen
                j += 1
                continue
            if nlow in _ENTITY_CONNECTORS and (j + 1) < n:
                nn_st, nn_en, nn_raw, _nn_low, nn_sent_start = tokens[j + 1]
                between2 = text[nen:nn_st]
                nn_is_cap = bool(nn_raw) and nn_raw[0].isupper() and any(ch.islower() for ch in nn_raw[1:])
                if nn_is_cap and not nn_sent_start and not any(ch in ".!?;:\n" for ch in between2):
                    phrase_end = nn_en
                    j += 2
                    continue
            break

        # If sentence-initial single word was skipped only when in stopset, multi-word phrase like "New York" still qualifies
        spans.append((st, phrase_end))
        i = j

    return spans


def _is_contextual_noun(
    idx: int,
    tokens: list[tuple[int, int, str, str, bool]],
    text: str,
) -> bool:
    st, en, raw, low, is_sent_start = tokens[idx]
    if len(low) < 2 or raw.isdigit() or not any(ch.isalpha() for ch in raw):
        return False
    if low in _NON_NOUN_WORDS:
        return False

    prev_low = tokens[idx - 1][3] if idx > 0 else ""
    prev_between = text[tokens[idx - 1][1] : st] if idx > 0 else ""
    prev_connected = idx > 0 and not any(ch in ".!?;:\n" for ch in prev_between)
    next_low = tokens[idx + 1][3] if (idx + 1) < len(tokens) else ""
    next_raw = tokens[idx + 1][2] if (idx + 1) < len(tokens) else ""
    next_between = text[en : tokens[idx + 1][0]] if (idx + 1) < len(tokens) else ""
    next_connected = (idx + 1) < len(tokens) and not any(ch in ",.!?;:\n" for ch in next_between)

    # Strong morphological noun endings override most ambiguity
    if any(low.endswith(sfx) for sfx in _STRONG_NOUN_SUFFIXES) and len(low) >= 5:
        return True

    # Mid-sentence proper noun is always a noun
    if not is_sent_start and raw[0].isupper() and any(ch.islower() for ch in raw[1:]):
        return True

    # All-caps acronym (e.g. IRGC, NIST, GPU) is a noun
    if len(raw) >= 2 and raw.isupper() and raw not in _NON_ACRONYMS:
        return True

    # Adverbs ending in -ly (except known nouns like family, supply, reply)
    if low.endswith("ly") and len(low) >= 4 and low not in _LY_NOUNS:
        return False

    # Context exclusions: infinitive "to <verb>" or modal "<modal> <verb>"
    if prev_connected and prev_low in _MODALS_AND_AUX:
        return False
    if prev_connected and prev_low == "to":
        # Allow nouns immediately after "to" only when clearly nominal or preceded by another noun/det
        return False

    # Past-tense / participle -ed unless immediately preceded by determiner ("the accused")
    if low.endswith("ed") and len(low) >= 5 and low not in {"speed", "breed", "creed", "seed", "weed", "need", "deed", "feed", "shed", "sled", "bed", "red", "hundred"}:
        if not (prev_connected and prev_low in ("the", "a", "an")):
            return False

    # Progressive -ing: verb after be-verbs ("is running"), noun after det/prep ("the building", "in shipping")
    if low.endswith("ing") and len(low) >= 5 and low not in {"thing", "king", "ring", "wing", "spring", "string", "ceiling", "morning", "evening", "feeling", "meaning", "meeting", "building", "wedding", "funding", "housing", "trading", "banking", "warning", "earning", "painting", "training", "learning", "hearing", "briefing", "listing", "setting", "routing", "caching"}:
        if prev_connected and prev_low in _BE_VERBS:
            return False
        if not (prev_connected and prev_low in _DETERMINERS_AND_PREPS):
            return False

    # Pure adjective morphology unless in known noun exception list or terminal noun after determiner
    if low not in _ADJ_NOUN_EXCEPTIONS and len(low) >= 5 and any(low.endswith(sfx) for sfx in _ADJ_SUFFIXES):
        # If directly modifying a following content word ("economic pressure"), treat as adjective, not noun
        if next_connected and next_low not in _NON_NOUN_WORDS and next_raw and next_raw[0].islower():
            return False
        if not (prev_connected and prev_low in ("the", "a", "an", "my", "our", "their", "your", "his", "her")):
            return False

    # Third-person singular verb after subject pronoun ("he knows", "it works", "that leads")
    if prev_connected and prev_low in _SUBJECT_PRONOUNS and low.endswith("s") and not low.endswith("ss"):
        return False

    # After determiner / possessive / preposition: strong noun position
    if prev_connected and prev_low in _DETERMINERS_AND_PREPS:
        return True

    # Remaining content words (>= 3 chars, not excluded above)
    return len(low) >= 3


def compute_overlay_highlights(
    text: str,
    *,
    entities: bool = False,
    nouns: bool = False,
    keywords: bool = False,
    keyword_matcher: "KeywordWatchMatcher | None" = None,
    vocab_terms: frozenset[str] | None = None,
    skip_trailing_word: bool = False,
) -> tuple[HighlightSpan, ...]:
    """Compute non-overlapping sorted HighlightSpans for a caption line body.

    Priority when multiple modes overlap: `keyword` > `entity` > `noun`.
    Returns `()` immediately with zero allocation when all 3 flags are False.
    """
    if not text or not (entities or nouns or keywords):
        return ()

    # Tokenize once for both entity and noun passes
    tokens: list[tuple[int, int, str, str, bool]] = []
    if entities or nouns:
        for m in _TOKEN_RE.finditer(text):
            st, en = m.start(), m.end()
            raw = m.group(0)
            prefix_txt = text[:st]
            is_sent_start = (not prefix_txt.strip()) or bool(_SENT_START_PUNCT_RE.search(prefix_txt))
            tokens.append((st, en, raw, raw.lower(), is_sent_start))

    # Collect raw spans by priority tier: 3=keyword, 2=entity, 1=noun
    candidates: list[tuple[int, int, int, str]] = []

    if keywords and keyword_matcher:
        _matched_terms, kw_spans = keyword_matcher.find_matches(text, body_only=False)
        for st, en in kw_spans:
            if en > st:
                candidates.append((3, st, en, "keyword"))

    if entities:
        for st, en in _find_entity_spans(text, tokens, vocab_terms):
            if en > st:
                candidates.append((2, st, en, "entity"))

    if nouns and tokens:
        limit = len(tokens)
        if skip_trailing_word and limit >= 1:
            last_end = tokens[-1][1]
            tail = text[last_end:]
            if not _TRAIL_PUNCT_RE.match(tail):
                limit -= 1
        for i in range(limit):
            if _is_contextual_noun(i, tokens, text):
                st, en = tokens[i][0], tokens[i][1]
                if en > st:
                    candidates.append((1, st, en, "noun"))

    if not candidates:
        return ()

    # Resolve overlaps deterministically: higher priority wins, then longer span, then earlier start
    candidates.sort(key=lambda item: (-item[0], -(item[2] - item[1]), item[1]))
    chosen: list[HighlightSpan] = []
    for _prio, st, en, kind in candidates:
        if any(not (en <= c.start or st >= c.end) for c in chosen):
            continue
        chosen.append(HighlightSpan(start=st, end=en, kind=kind))

    chosen.sort(key=lambda s: s.start)
    return tuple(chosen)
