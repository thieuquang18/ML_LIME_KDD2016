# -*- coding: utf-8 -*-
import csv
import io
import json
import re
import tarfile
import sys
from typing import cast
from html import unescape
from pathlib import Path
from urllib.request import Request, urlopen

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.utils import Bunch

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
RESULTS = SOURCE / "results"
CATEGORIES = ["alt.atheism", "soc.religion.christian"]
DATA_URL = "https://raw.githubusercontent.com/marcotcr/lime-experiments/master/religion_dataset.tar.gz"

def religion_webpages():
    print("Downloading authors' religion benchmark...", flush=True)
    request = Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=90) as response:
        blob = response.read()
    texts, targets = [], []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            name = item.name.lower()
            label = 0 if "atheis" in name else (1 if "christ" in name else None)
            if label is None or item.size > 2_000_000:
                continue
            member = archive.extractfile(item)
            if member is None:
                continue
            content = member.read().decode(
                "utf-8", errors="replace"
            )
            content = re.sub(
                r"(?is)<(script|style)\b.*?</\1>", " ", content
            )
            content = unescape(re.sub(r"(?s)<[^>]*>", " ", content))
            content = re.sub(r"\s+", " ", content).strip()
            if len(content.split()) >= 15:
                texts.append(content)
                targets.append(label)
    counts = [targets.count(0), targets.count(1)]
    print("Religion webpages by class:", counts, flush=True)
    if min(counts) < 100:
        raise RuntimeError(
            "Cannot identify both religion classes. Report not modified."
        )
    return texts, targets, counts

def experiment(label, clean, web_texts, web_labels):
    remove = ("headers", "footers", "quotes") if clean else ()
    train = cast(Bunch, fetch_20newsgroups(
        subset="train", categories=CATEGORIES, remove=remove,
        return_X_y=False,
    ))
    test = cast(Bunch, fetch_20newsgroups(
        subset="test", categories=CATEGORIES, remove=remove,
        return_X_y=False,
    ))

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, min_df=2, max_features=15000
        )),
        ("svm", SVC(kernel="rbf")),
    ])

    search = GridSearchCV(
        pipeline,
        {"svm__C": [1.0, 10.0],
         "svm__gamma": ["scale", 0.1]},
        cv=3,
        scoring="accuracy",
        n_jobs=1,
        refit=True,
    )

    print("Training:", label, flush=True)
    search.fit(train.data, train.target)
    model = search.best_estimator_

    result = {
        "model": label,
        "n_train": len(train.data),
        "n_test": len(test.data),
        "n_religion": len(web_texts),
        "newsgroups_accuracy": float(
            accuracy_score(test.target, model.predict(test.data))
        ),
        "religion_accuracy": float(
            accuracy_score(web_labels, model.predict(web_texts))
        ),
        "cv_accuracy": float(search.best_score_),
        "best_C": float(search.best_params_["svm__C"]),
        "best_gamma": str(search.best_params_["svm__gamma"]),
    }

    print(
        label,
        "20NG:", round(result["newsgroups_accuracy"] * 100, 2),
        "Religion:", round(result["religion_accuracy"] * 100, 2),
        flush=True,
    )
    return result

def main():
    web_texts, web_labels, counts = religion_webpages()

    rows = [
        experiment("original", False, web_texts, web_labels),
        experiment("cleaned_headers", True, web_texts, web_labels),
    ]

    RESULTS.mkdir(exist_ok=True)

    summary = {
        "scope": "near-paper comparison; not exact replication",
        "paper_original_pct": [94.0, 57.3],
        "paper_cleaned_pct": [88.6, 69.0],
        "external_counts": counts,
        "source": DATA_URL,
        "results": rows,
    }

    (RESULTS / "paper_text_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (RESULTS / "paper_text_comparison.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("FINISHED: results saved. Update report from verified results separately.")

if __name__ == "__main__":
    main()
