# Natural Language Processing (NLP)

Let us consider a corpus (collection of documents) with the following sentences, along with their preprocessed tokens (after removing stopwords and punctuation):

1. "I love the movie, it was great." -> `(love, movie, great)`
2. "The movie is bad, I hate it." -> `(movie, bad, hate)`
3. "Great acting, great story." -> `(great, acting, great, story)`
4. "Bad acting, bad story." -> `(bad, acting, bad, story)`

**Vocabulary (Unique Words):** `acting`, `bad`, `great`, `hate`, `love`, `movie`, `story` (7 words)

\---

## 1\. Bag of Words (BoW)

Bag of Words represents each document as a vector of word counts based on the vocabulary.

|Document|acting|bad|great|hate|love|movie|story|
|-|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
|**Doc 1**|0|0|1|0|1|1|0|
|**Doc 2**|0|1|0|1|0|1|0|
|**Doc 3**|1|0|2|0|0|0|1|
|**Doc 4**|1|2|0|0|0|0|1|

\---

## 2\. One-Hot Encoding (OHE)

One-Hot Encoding represents each unique word in the vocabulary as a binary vector with a `1` in the position corresponding to that word and `0`s elsewhere.

|Word|acting|bad|great|hate|love|movie|story|
|-|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
|**acting**|1|0|0|0|0|0|0|
|**bad**|0|1|0|0|0|0|0|
|**great**|0|0|1|0|0|0|0|
|**hate**|0|0|0|1|0|0|0|
|**love**|0|0|0|0|1|0|0|
|**movie**|0|0|0|0|0|1|0|
|**story**|0|0|0|0|0|0|1|

\---

## 3\. TF-IDF (Term Frequency - Inverse Document Frequency)

### A. Term Frequency (TF)

```text
TF(t, d) = (Number of times term 't' appears in document 'd') / (Total number of terms in document 'd')
```

* **Doc 1:** `(love, movie, great)` — Total words = 3

  * `TF(love)`  = 1/3 = 0.33
  * `TF(movie)` = 1/3 = 0.33
  * `TF(great)` = 1/3 = 0.33
* **Doc 2:** `(movie, bad, hate)` — Total words = 3

  * `TF(movie)` = 1/3 = 0.33
  * `TF(bad)`   = 1/3 = 0.33
  * `TF(hate)`  = 1/3 = 0.33
* **Doc 3:** `(great, acting, great, story)` — Total words = 4

  * `TF(great)`  = 2/4 = 0.50
  * `TF(acting)` = 1/4 = 0.25
  * `TF(story)`  = 1/4 = 0.25
* **Doc 4:** `(bad, acting, bad, story)` — Total words = 4

  * `TF(bad)`    = 2/4 = 0.50
  * `TF(acting)` = 1/4 = 0.25
  * `TF(story)`  = 1/4 = 0.25

### B. Inverse Document Frequency (IDF)

```text
IDF(t) = log10( N / DF(t) )
```

Where `N = 4` (total number of documents) and `DF(t)` is the number of documents containing term `t`.

* `IDF(love)`   = log10(4/1) = 0.6021
* `IDF(hate)`   = log10(4/1) = 0.6021
* `IDF(movie)`  = log10(4/2) = 0.3010
* `IDF(acting)` = log10(4/2) = 0.3010
* `IDF(story)`  = log10(4/2) = 0.3010
* `IDF(bad)`    = log10(4/2) = 0.3010
* `IDF(great)`  = log10(4/2) = 0.3010

*(Note: Multiply `TF \* IDF` to get the final TF-IDF score for each word).*

\---

## 4\. Cosine Similarity

Cosine similarity measures the cosine of the angle between two document vectors (`A` and `B`) to determine how similar they are.

```text
                  A . B
cos(theta) =  -------------
               ||A|| \* ||B||
```

**Example using Bag of Words vectors for Doc 1 (`A`) and Doc 2 (`B`):**

* `A = \[0, 0, 1, 0, 1, 1, 0]`
* `B = \[0, 1, 0, 1, 0, 1, 0]`
1. **Dot Product (`A . B`):**
`(0\*0) + (0\*1) + (1\*0) + (0\*1) + (1\*0) + (1\*1) + (0\*0) = 1`
2. **Magnitudes (`||A||` and `||B||`):**
`||A|| = sqrt(1^2 + 1^2 + 1^2) = sqrt(3)`
`||B|| = sqrt(1^2 + 1^2 + 1^2) = sqrt(3)`
3. **Similarity:**
`cos(theta) = 1 / (sqrt(3) \* sqrt(3)) = 1 / 3 = 0.33`

\---

## 5\. Word2Vec (Word to Vector)

Unlike BoW or One-Hot Encoding, **Word2Vec** is a neural network-based technique that learns dense vector representations (embeddings) of words. It captures semantic meaning and context—meaning words used in similar contexts (like `great` and `love`, or `bad` and `hate`) will have vectors close to each other in vector space.

**Two main architectures:**

1. **CBOW (Continuous Bag of Words):** Predicts a target word based on its surrounding context words.
2. **Skip-Gram:** Predicts surrounding context words given a single target word.

