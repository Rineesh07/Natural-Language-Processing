
# 🎬 Netflix Content-Based Recommendation System

## 📌 Project Overview

The **Netflix Content-Based Recommendation System** is a Machine Learning project that recommends similar movies and TV shows based on their descriptions.

This project uses **Natural Language Processing (NLP)** techniques and **TF-IDF Vectorization** to convert textual descriptions into numerical vectors. It then calculates the similarity between different titles using **Cosine Similarity** and recommends the top 10 most similar movies or TV shows.

The system helps users discover content based on the description of a title they already like.

## 🎯 Objectives

- Analyze the Netflix dataset containing movies and TV shows.
- Perform data exploration and identify missing values.
- Convert textual descriptions into numerical representations.
- Calculate similarity between Netflix titles.
- Recommend the top 10 similar movies or TV shows.
- Build a content-based recommendation system using NLP.

## 📂 Dataset

**Dataset:** Netflix Movies and TV Shows

The dataset contains information about Netflix titles, including:

| Column | Description |
|---|---|
| show_id | Unique ID of each title |
| type | Movie or TV Show |
| title | Name of the title |
| director | Director of the title |
| cast | Actors involved |
| country | Country of production |
| date_added | Date added to Netflix |
| release_year | Release year |
| rating | Content rating |
| duration | Movie duration or TV show seasons |
| listed_in | Genre and category |
| description | Brief description of the title |

**Dataset size:** 7,787 records and 12 columns.

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Natural Language Processing (NLP)

## ⚙️ Project Workflow

### 1. Data Loading

Loaded the Netflix dataset using Pandas.

```python
dataset = pd.read_csv("netflix_titles.csv")
dataset.head()
```

### 2. Exploratory Data Analysis (EDA)

- Examined dataset structure.
- Identified unique values in each column.
- Checked missing values.
- Analyzed the dataset features.

### 3. Handling Missing Values

Filled missing descriptions with empty strings.

```python
dataset['description'] = dataset['description'].fillna('')
```

### 4. TF-IDF Vectorization

Used `TfidfVectorizer` to convert movie and TV show descriptions into numerical vectors.

TF-IDF stands for **Term Frequency–Inverse Document Frequency**.

It measures the importance of words in a document relative to the entire collection of documents.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(stop_words='english')

tfidf_matrix = tfidf.fit_transform(dataset['description'])

print(tfidf_matrix.shape)
```

Output:

```text
(7787, 17905)
```

### 5. Cosine Similarity

Used Cosine Similarity to calculate the similarity between Netflix titles based on their description vectors.

```python
from sklearn.metrics.pairwise import linear_kernel

cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
```

Cosine Similarity measures the cosine of the angle between two vectors.

A higher similarity score indicates more similar descriptions.

### 6. Creating Title Indices

Created a mapping between Netflix titles and their corresponding dataset indices.

```python
indices = pd.Series(
    dataset.index,
    index=dataset['title']
).drop_duplicates()
```

### 7. Recommendation Function

Developed a recommendation function that accepts a title and returns the top 10 similar Netflix titles.

```python
def get_recommendations(title, cosine_sim=cosine_sim):

    idx = indices[title]

    sim_scores = list(enumerate(cosine_sim[idx]))

    sim_scores = sorted(
        sim_scores,
        key=lambda x: x[1],
        reverse=True
    )

    sim_scores = sim_scores[1:11]

    movie_indices = [i[0] for i in sim_scores]

    return dataset['title'].iloc[movie_indices]
```

## 🚀 Sample Recommendation

**Input:**

```python
get_recommendations('Agent Raghav')
```

**Output:**

```text
Exes Baggage
Enola Holmes
Mark Gatiss: A Study in Sherlock
Oddbods: Party Monsters
Party Monsters
Republic of Doyle
Belief: The Possession of Janet Moses
The Liar
Anjaan: Special Crimes Unit
Krish Trish and Baltiboy: Comics of India
Mystic Whispers
```

*Note: The actual output depends on the dataset and similarity scores. The function returns the top 10 recommendations.*

## 📊 Model Details

| Component | Technique |
|---|---|
| Text Processing | NLP |
| Feature Extraction | TF-IDF Vectorization |
| Similarity Measurement | Cosine Similarity |
| Recommendation Approach | Content-Based Filtering |
| Recommendation Count | Top 10 |

## 📁 Project Structure

```text
Netflix-Recommendation-System/
│
├── netflix_titles.csv
├── Netflix_Recommendation.ipynb
├── README.md
│
└── requirements.txt
```

## ▶️ How to Run the Project

**Step 1:** Clone the repository.

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2:** Navigate to the project directory.

```bash
cd Netflix-Recommendation-System
```

**Step 3:** Install the required libraries.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

**Step 4:** Open Jupyter Notebook.

```bash
jupyter notebook
```

**Step 5:** Open `Netflix_Recommendation.ipynb` and execute the cells.

## 🔮 Future Improvements

- Build an interactive web application using Streamlit.
- Include genre, cast, director, and country information in recommendations.
- Improve recommendations using additional content features.
- Add a search interface for users.
- Deploy the recommendation system online.

## 🏁 Conclusion

This project demonstrates how Machine Learning and Natural Language Processing can be used to build a Content-Based Recommendation System.

By combining TF-IDF Vectorization and Cosine Similarity, the system identifies similar Netflix titles based on their descriptions and recommends relevant content to users.

## 👨‍💻 Author

**Sunny Rineesh**

- GitHub: [Sunny Rineesh](https://github.com/SunnyRineesh)

---

⭐ If you find this project interesting, consider giving the repository a star!
