"""Group related highlights for expansion, writing and display. Keep every source row intact."""
import re
import unicodedata


def features(row):
    def normalize(text):
        text = unicodedata.normalize("NFKC", text).casefold()
        return re.sub(r"[\W_]+", "", text)

    title = unicodedata.normalize("NFKC", row.get("title", "")).casefold()
    # Require corroboration beyond a shared product name or a general tag.
    names = set(re.findall(r"[a-z][a-z0-9α-ω.+-]{2,}", title))
    text = normalize(row.get("summary", ""))
    pairs = {text[i:i+2] for i in range(len(text)-1)}
    return text, names, pairs, set(row.get("tags", [])), normalize(title)


def related(a, b):
    text, names, pairs, tags, title = a
    other, identifiers, grams, labels, heading = b
    if text and text == other:
        return True
    common = names & identifiers
    if names and identifiers and not common:
        return False
    overlap = len(pairs & grams) / max(1, min(len(pairs), len(grams)))
    if common and any(x in text and x in other for x in common):
        # Discount the shared name itself when comparing the remaining task.
        noise = {x[i:i+2] for x in common for i in range(len(x)-1)}
        evidence = (pairs & grams) - noise
        return len(evidence) >= 5 and (overlap >= .23 or (bool(tags & labels) and overlap >= .15))
    return overlap >= .70 or (len(title) >= 5 and title == heading and overlap >= .35)


def focus_groups(rows):
    groups = []
    by_date = {}
    for i, row in enumerate(rows, 1):
        if not row.get("important"):
            continue
        feature = features(row)
        anchors = by_date.setdefault(row["date"], [])
        for anchor, members in anchors:
            if related(feature, anchor):
                members.append(i)
                break
        else:
            members = [i]
            anchors.append((feature, members))
            groups.append(members)
    return groups
