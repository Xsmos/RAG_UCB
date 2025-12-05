# Assignment 3 – Building Your Own RAG System

> CS288 – Assignment 3, designed by Sewon Min.:contentReference[oaicite:0]{index=0}  

This repository implements an end-to-end Retrieval-Augmented Generation (RAG) system for **factoid question answering about UC Berkeley EECS**, based on the assignment specification.

The system must:
- Answer questions whose answers can be **extracted from pages under `eecs.berkeley.edu`**.
- Use retrieval over a document collection (crawled from the EECS website) to augment a language model.
- Be efficient enough to answer each question **in ≤ 1 second** at inference time.:contentReference[oaicite:1]{index=1}  

---

## 1. Task Overview

Large language models (LLMs) are strong on many general questions, but perform poorly on **niche domains** where world knowledge is incomplete. RAG aims to fix this by **combining an LLM with a retriever over a domain-specific document collection**.

In this assignment, the domain is **UC Berkeley EECS**:

- The model should answer questions that can be answered from pages matching the regex:​:contentReference[oaicite:2]{index=2}  
  ```text
  https?:\/\/(?:www\d*\.)?eecs\.berkeley\.edu(?:\/[^\s]*)?

* Pages requiring login/credentials **must be excluded**.
* Questions that require **aggregation over multiple paragraphs** are out of scope for this assignment.
* Only **plain text** is considered; images/figures/tables are ignored.
* All questions and answers are in **English**.

You are expected to go through the **full ML pipeline**:

1. Data creation and annotation.
2. Data collection and cleaning.
3. Model design and implementation.
4. Evaluation, ablation, and reporting.

---

## 2. Key Milestones

The assignment is structured into four main checkpoints:

1. **Understand the task specification and annotate evaluation data.**
2. **Prepare your raw data** (crawl and clean the EECS site).
3. **Develop a RAG model** (datastore, retriever, generator).
4. **Generate results, run ablations, write a report, and submit your work.**

Each of these steps is detailed below.

---

## 3. Evaluation Data: Task Spec & Annotation

### 3.1 Task Definition

You will work on **factoid QA**:

* Input: a natural-language question about EECS.
* Output: a short answer that can be **extracted from one paragraph** of a page under `eecs.berkeley.edu`.

Types of questions include (examples from the spec, paraphrased):

* **LLM-only likely sufficient** (may not need retrieval):

  * e.g., “Which university did Dan Klein receive his Ph.D. from?”
* **LLM + retrieval helpful**:

  * e.g., “In which year did Dan Klein receive the Grace Murray Hopper Award?”
  * e.g., “How many GSI hours are required for Berkeley EECS doctoral students?”
* **Retrieval essentially required**:

  * e.g., “What is Dan Klein’s office number?”
  * e.g., “Which email address should CS PhD students send their PhD Student Review to?”
* **Temporally sensitive questions**:

  * e.g., “What is the title of the dissertation of Dan Klein’s most recent PhD graduate?”
  * e.g., “Who is the winner of the Eugene L. Lawler Prize in 2024–25?”

### 3.2 Building the Evaluation Set

You must **create your own test/evaluation data** by browsing the EECS website. This evaluation set is crucial for testing and analyzing your model.

Guidelines:

* **Domain relevance**
  All questions should be about **EECS** and answerable from `eecs.berkeley.edu`.

* **Diversity**
  Cover a **wide range** of topics and question types within EECS (faculty, degree requirements, admin info, awards, etc.).

* **Size**
  The evaluation set should be **large enough to distinguish good vs. bad models**.
  The spec recommends **at least ~100 questions**.

* **Quality / Inter-Annotator Agreement (IAA)**

  * Two team members should annotate a **random subset** of the evaluation questions.
  * Compute **IAA** on this subset to estimate data quality.

(For this repo, you may store evaluation data in e.g. `data/eval.jsonl` or `data/eval.csv`.)

---

## 4. Preparing Raw Data (Crawling & Cleaning)

To build the knowledge base for RAG, you must **crawl EECS websites** and collect HTML pages.

### 4.1 Crawling

* Target: pages under `eecs.berkeley.edu` matching the provided regex.
* Ignore non-HTML files such as:

  * PDF
  * JPG/PNG
  * Other binary resources
* Respect basic web-scraping hygiene (throttling, avoiding repeated hits, etc., if implemented).

### 4.2 Cleaning & Conversion

You need to **clean HTML and convert it into a model-friendly text format**. Possible tools (mentioned in the spec):

* [`beautifulsoup4`](https://www.crummy.com/software/BeautifulSoup/)
* [`resiliparse`](https://github.com/fhamborg/resiliparse)
* Prompting an LLM to clean HTML into more readable text.

By the end of this step, you should have a **collection of cleaned documents** (e.g., JSONL, plain text files, or any format your retriever expects). This will serve as the **datastore** / knowledge resource in your RAG pipeline.

---

## 5. RAG Model Design

You must build a RAG system with (at least) the following components:

1. **Datastore**

   * Holds the cleaned EECS documents (or chunks/passages).

2. **Document & Query Embedder**

   * For dense retrieval, an embedding model that encodes both queries and documents into a shared vector space.

3. **Retrieval Index**

   * E.g., FAISS index, BM25 index, or hybrid.
   * Must support fast lookup so that each question can be answered in ≤ 1 second.

4. **Generator (LLM)**

   * Takes the question and retrieved documents/passages.
   * Generates a concise final answer string.

You may use external libraries such as:

* Hugging Face Transformers
* vLLM / SGLang
* BM25 implementations (e.g., `pyserini`)
* FAISS

If a specific library is questionable, the original assignment requires checking with the instructor.

### 5.1 Design Questions to Consider

The spec highlights several **design choices you should explore**:

* **Retrieval unit**

  * Full document vs. paragraph vs. fixed-length chunk.
  * If chunking, how many words/tokens per chunk?

* **Retrieval type**

  * Sparse retrieval (e.g., BM25)?
  * Dense retrieval?
  * Hybrid (combining both)?

* **Embedding model** (for dense retrieval)

  * Which model family?
  * Which FAISS index type (Flat, IVF, HNSW, etc.)?

* **Top-K retrieval**

  * How many documents/passages to retrieve per query?

* **LLM input format**

  * How to structure the prompt with:

    * the question
    * retrieved contexts
    * any instructions for concise answering.

* **LLM choice**

  * For faster iteration, the spec recommends starting with **≤ 8B parameter models**.

* **Latency constraint**

  * Each question must be answered in **≤ 1 second** at inference time.

---

## 6. Evaluation, Ablations, and Reporting

You will test your model on your **self-constructed evaluation set** and compute:

* **Exact Match (EM)**

  * Token-based; 1 if predicted answer tokens exactly match reference tokens (after normalization), else 0.
* **F1 score**

  * Token-level F1 between prediction and reference answer tokens.

Because these metrics depend on token overlap, your system’s textual answers should be **as concise as possible** (no long paragraphs).

### 6.1 Ablation Studies

Use EM and F1 to run **ablations** over design decisions, such as:

* Chunk size.
* Top-K value in retrieval.
* Sparse vs. dense vs. hybrid retrieval.
* Different LLMs or prompts.

Choose a final system configuration based on these comparisons, and report your design choices and results.

### 6.2 Validation Data

Two days before class, the instructors release **“validation” data** with a similar distribution as the hidden final test set. You have **two days** to:

* Run your system on this validation set.
* Use the results to refine your model (e.g., tweak hyperparameters, prompts, retriever settings).

---

## 7. Optional: Further Improvements

If you complete the core steps above, you already get full credit. The assignment also suggests optional ideas to **further improve performance or creativity**, with up to **5 bonus points** for selected top teams.

Examples (paraphrased):

* **Document rewriting**
  Use an LLM to rewrite documents into a format easier for the generator LLM to consume.

* **Synthetic QA generation for training**
  Use an LLM to generate many (question, answer) pairs:

  * Fine-tune the RAG system.
  * Or train a non-retrieval LLM to memorize questions.
  * Or build a retrieval model over question embeddings and “copy” the stored answer at test time.

* **Long-context LLM**
  Use a long-context LLM without retrieval, feeding large chunks of the EECS corpus.

Any such method is allowed as long as **no external internet access is used at runtime** (offline use during preprocessing is allowed).

---

## 8. Demo & Submission Requirements

> Note: In the current PDF, the instructions for an online demo are marked as TODO.

For the **final submission**, you should provide:

* **Code + model artifacts**, including:

  * Datastore / index
  * All necessary scripts

* Two required shell scripts:

  1. `deploy.sh`

     * Assumes a fresh conda environment.
     * Installs all dependencies.
     * Loads the model and prepares the system.
     * This step may take up to ~10 minutes.

  2. `run.sh data/questions.txt data/answers.txt`

     * Assumes `data/questions.txt` exists with **one question per line**.
     * Sends each question to the loaded model.
     * Writes the corresponding answers to `data/answers.txt`, preserving line order:

       * The *i*-th line of `data/answers.txt` is the answer to the *i*-th question.
       * Each answer must fit on a single line (no internal newline characters).
     * Processing **100 questions** must finish within **2 minutes**.

---

## 9. Suggested Repository Structure (for this implementation)

(This part is not mandated by the PDF, but is included here to help LLM tools understand the project layout.)

```text
.
├── README.md                 # This file
├── data/
│   ├── raw_html/             # Crawled raw EECS HTML pages
│   ├── corpus/               # Cleaned documents / chunks for the datastore
│   ├── eval.jsonl            # Evaluation questions + answers
│   ├── questions.txt         # Questions for run.sh input
│   └── answers.txt           # Answers generated by run.sh
├── src/
│   ├── crawl_eecs.py         # Crawler for eecs.berkeley.edu
│   ├── clean_html.py         # HTML → cleaned text conversion
│   ├── build_index.py        # Build FAISS/BM25 index over documents
│   ├── retriever.py          # Retrieval API
│   ├── generator.py          # LLM interface & prompting
│   ├── rag_pipeline.py       # End-to-end RAG system
│   └── eval_metrics.py       # EM/F1 computation
├── deploy.sh                 # Install deps + load model
└── run.sh                    # Batch inference script as per spec
```

You can adapt this structure as needed, as long as `deploy.sh` and `run.sh` behave according to the assignment requirements.

---

## 10. Notes for This Repo / Codex

* This README is written to **mirror the official assignment description** so that code-assist tools can understand the full task context.
* When modifying or extending the project, update this README to reflect:

  * The actual corpus format and index type in use.
  * The chosen LLM and retrieval method.
  * Any deviations from the original spec (e.g., skipping online demo, custom evaluation sets).


