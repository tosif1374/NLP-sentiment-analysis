"""
Project 4 - Step 0: Synthetic Dataset Generation
Generates a realistic e-commerce product review dataset with the schema:
review_id, product_category, review_text, rating, sentiment

Sentiment label is derived from rating (>=4 -> Positive, <=2 -> Negative),
mirroring real-world labeling conventions (e.g. Amazon review datasets).
Rating == 3 (neutral) reviews are excluded to keep this a clean binary
classification task, consistent with the brief's Positive/Negative mandate.
"""

import random
import csv
import os

random.seed(42)

OUT_PATH = "/home/claude/project4/data/product_reviews_raw.csv"

CATEGORIES = [
    "Electronics", "Home & Kitchen", "Clothing", "Beauty & Personal Care",
    "Sports & Outdoors", "Books", "Toys & Games", "Office Supplies",
    "Pet Supplies", "Mobile Accessories"
]

# Template fragments designed to stress-test the pipeline:
# - explicit negations ("not good", "not great", "wasn't happy")
# - sarcasm-adjacent but still clearly negative phrasing
# - mixed-length reviews, casing variance, punctuation noise, HTML breaks
# - bigram-relevant phrases ("not good", "not worth", "highly recommend")

POSITIVE_TEMPLATES = [
    "This {product} exceeded my expectations. The build quality is excellent and it works perfectly.",
    "Absolutely love this {product}! Highly recommend to anyone looking for quality.",
    "Great value for money. The {product} arrived on time and works as described.",
    "I am very happy with this purchase. The {product} is durable and easy to use.",
    "Five stars! This {product} is fantastic and exactly what I needed.",
    "Superb quality. The {product} feels premium and performs flawlessly.",
    "Best {product} I have ever bought. Customer service was also amazing.",
    "Works perfectly and looks great. Very satisfied with this {product}.",
    "The {product} is comfortable, well made, and worth every rupee.",
    "Impressive performance for the price. Would definitely buy this {product} again.",
    "Fast delivery and the {product} was exactly as pictured. Couldn't be happier.",
    "This is not bad at all, it is genuinely one of the best {product}s I've used.",
    "Not disappointed in the slightest, this {product} works wonderfully.",
    "Excellent packaging, excellent {product}, excellent experience overall!!!",
    "My family loves this {product}. It is sturdy, reliable, and stylish.",
    "The {product} took a while to arrive but honestly it was worth the wait.",
    "Not the cheapest {product} out there, but the quality justifies the price.",
    "Setup was a little confusing at first, however the {product} works great once configured.",
    "It's decent. Does what it says and the {product} hasn't given me any trouble so far.",
    "I had low expectations for this {product} but it actually turned out alright.",
    "A bit basic looking, but the {product} performs better than pricier alternatives I've tried.",
    "Okay so I wasn't sure about this {product} at first, but it grew on me. Works fine.",
    "The {product} is fine for everyday use, nothing fancy but it gets the job done reliably.",
    "Honestly surprised by how well this {product} holds up. No complaints after a month.",
    "Packaging could be better but the {product} itself is solid and functions as expected.",
]

NEGATIVE_TEMPLATES = [
    "This {product} is terrible. It stopped working within a week.",
    "Very disappointed. The {product} arrived broken and customer service was unhelpful.",
    "Not good at all. The {product} feels cheap and flimsy.",
    "Waste of money. This {product} does not work as advertised.",
    "I am not happy with this {product}. It is not worth the price.",
    "Poor quality control. The {product} had defects right out of the box.",
    "The {product} stopped functioning after two days. Totally unreliable.",
    "Horrible experience. The {product} was not as described and support was rude.",
    "Not recommended. The {product} broke almost immediately.",
    "This {product} is not great, it malfunctioned on the very first use.",
    "Extremely disappointed with the build quality of this {product}.",
    "Avoid this {product}. It is overpriced and underperforms badly.",
    "The {product} arrived damaged and the return process was a nightmare. <br> Not worth it.",
    "Awful. The {product} is nowhere near as good as advertised. TERRIBLE!!!",
    "I regret buying this {product}. It is not durable and not comfortable.",
    "The {product} looks nice on the shelf but honestly it barely works.",
    "I wanted to like this {product}, the design is decent, but performance is disappointing.",
    "Good packaging and quick delivery, too bad the {product} itself stopped working in days.",
    "It's not the worst {product} I've owned, but I still wouldn't buy it again.",
    "Started out fine, the {product} just slowly got worse and now it's basically useless.",
    "Looks premium, feels cheap. The {product} just didn't hold up the way I hoped.",
    "Expected more for this price honestly, the {product} feels like a downgrade from older models.",
    "The {product} works, technically, but the experience overall left a lot to be desired.",
    "Customer support was polite enough but the {product} itself is just not good.",
    "I really tried to make this {product} work for me, sadly it just kept giving issues.",
]

PRODUCT_NOUNS = [
    "phone case", "bluetooth speaker", "running shoes", "blender", "notebook",
    "backpack", "wireless mouse", "face cream", "yoga mat", "desk lamp",
    "water bottle", "board game", "office chair", "dog leash", "earbuds",
    "frying pan", "novel", "charger cable", "laptop stand", "t-shirt",
]

AMBIGUOUS_POSITIVE = [
    "Mixed feelings honestly, but on balance the {product} did what I needed.",
    "Not perfect, has some quirks, but I'd still say the {product} is worth it overall.",
]
AMBIGUOUS_NEGATIVE = [
    "Mixed feelings honestly, the {product} just didn't quite work out for me in the end.",
    "Has some good points, but overall the {product} fell short of what I expected.",
]


def make_review(template, product, extra_noise=False):
    text = template.format(product=product)
    if extra_noise:
        noise_options = [" <br>", "!!!", "...", "  ", " :("]
        text += random.choice(noise_options)
    return text


def generate_rows(n_positive=420, n_negative=400):
    rows = []
    rid = 1

    for _ in range(n_positive):
        template = random.choice(POSITIVE_TEMPLATES)
        product = random.choice(PRODUCT_NOUNS)
        category = random.choice(CATEGORIES)
        rating = random.choices([5, 4], weights=[0.65, 0.35])[0]
        text = make_review(template, product, extra_noise=random.random() < 0.15)
        rows.append({
            "review_id": rid,
            "product_category": category,
            "review_text": text,
            "rating": rating,
            "sentiment": "Positive"
        })
        rid += 1

    for _ in range(n_negative):
        template = random.choice(NEGATIVE_TEMPLATES)
        product = random.choice(PRODUCT_NOUNS)
        category = random.choice(CATEGORIES)
        rating = random.choices([1, 2], weights=[0.6, 0.4])[0]
        text = make_review(template, product, extra_noise=random.random() < 0.15)
        rows.append({
            "review_id": rid,
            "product_category": category,
            "review_text": text,
            "rating": rating,
            "sentiment": "Negative"
        })
        rid += 1

    random.shuffle(rows)
    # Re-sequence review_id after shuffle for a clean look
    for i, r in enumerate(rows, start=1):
        r["review_id"] = i
    return rows


def inject_data_quality_issues(rows, n_duplicates=12, n_missing=6):
    """Mimic real-world messiness: a few duplicate reviews and a few
    missing review_text fields, so the pipeline has to handle them."""
    # Duplicates
    for _ in range(n_duplicates):
        src = random.choice(rows).copy()
        rows.append(src)

    # Missing text (simulate corrupted scrape)
    idxs = random.sample(range(len(rows)), n_missing)
    for i in idxs:
        rows[i] = rows[i].copy()
        rows[i]["review_text"] = ""

    random.shuffle(rows)
    for i, r in enumerate(rows, start=1):
        r["review_id"] = i
    return rows


def generate_holdout_set(n=40):
    """
    Generates a held-out stress-test set using phrasing that does NOT appear
    in the training templates. This evaluates genuine generalization rather
    than memorization of template vocabulary -- a more honest test of the
    pipeline than an in-distribution train/test split alone.
    """
    holdout_positive = [
        "Honestly impressed, this {product} held up better than I expected after daily use.",
        "Solid purchase. The {product} does exactly what it promises without any fuss.",
        "Took a chance on this {product} and it paid off, works smoothly every time.",
        "Pleasantly surprised by the quality given the price point of this {product}.",
        "After three weeks the {product} still performs like new, no issues so far.",
        "Simple to set up and the {product} has been reliable since day one.",
        "Better than the reviews led me to believe, this {product} is genuinely good.",
        "The {product} feels sturdy and well finished, glad I picked this one.",
        "No regrets here, the {product} works smoothly and looks sharp too.",
        "Functions exactly as intended, this {product} has earned a spot in my routine.",
    ]
    holdout_negative = [
        "Sadly the {product} died on me after barely two uses, quite frustrating.",
        "Wish I had read more reviews first, this {product} just isn't reliable.",
        "Cheaply made and the {product} rattles whenever you move it around.",
        "The {product} looked promising in photos but reality was underwhelming.",
        "Kept having connection issues with this {product}, eventually gave up on it.",
        "Returned the {product} within a week, simply not built to last.",
        "The stitching came apart on this {product} almost immediately, disappointing.",
        "Customer support ghosted me after the {product} arrived faulty.",
        "Way too fragile for daily use, this {product} cracked within days.",
        "Underwhelmed overall, the {product} just doesn't match its description.",
    ]

    rows = []
    rid = 1
    for _ in range(n // 2):
        product = random.choice(PRODUCT_NOUNS)
        text = random.choice(holdout_positive).format(product=product)
        rows.append({"review_id": rid, "review_text": text, "sentiment": "Positive"})
        rid += 1
    for _ in range(n // 2):
        product = random.choice(PRODUCT_NOUNS)
        text = random.choice(holdout_negative).format(product=product)
        rows.append({"review_id": rid, "review_text": text, "sentiment": "Negative"})
        rid += 1

    # Add the genuinely ambiguous/mixed-sentiment cases too
    for tmpl in AMBIGUOUS_POSITIVE:
        product = random.choice(PRODUCT_NOUNS)
        rows.append({"review_id": rid, "review_text": tmpl.format(product=product), "sentiment": "Positive"})
        rid += 1
    for tmpl in AMBIGUOUS_NEGATIVE:
        product = random.choice(PRODUCT_NOUNS)
        rows.append({"review_id": rid, "review_text": tmpl.format(product=product), "sentiment": "Negative"})
        rid += 1

    random.shuffle(rows)
    for i, r in enumerate(rows, start=1):
        r["review_id"] = i
    return rows


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    rows = generate_rows()
    rows = inject_data_quality_issues(rows)

    fieldnames = ["review_id", "product_category", "review_text", "rating", "sentiment"]
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} rows -> {OUT_PATH}")
    pos = sum(1 for r in rows if r["sentiment"] == "Positive")
    neg = sum(1 for r in rows if r["sentiment"] == "Negative")
    print(f"Positive: {pos} | Negative: {neg}")

    # Held-out generalization stress set (unseen phrasing + ambiguous cases)
    holdout_rows = generate_holdout_set(n=40)
    holdout_path = "/home/claude/project4/data/holdout_unseen_reviews.csv"
    with open(holdout_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review_id", "review_text", "sentiment"])
        writer.writeheader()
        writer.writerows(holdout_rows)
    print(f"Generated {len(holdout_rows)} held-out rows -> {holdout_path}")


if __name__ == "__main__":
    main()
