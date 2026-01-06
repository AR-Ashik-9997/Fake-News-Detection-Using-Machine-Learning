# Real-Fake News Detection

## Project Overview

This project develops an intelligent system to automatically classify news articles as "real" or "fake" using machine learning techniques. In an era of rampant misinformation, this tool aims to assist in content verification, promoting media literacy and informed decision-making. The implementation leverages the Multinomial Naive Bayes classifier, a probabilistic model well-suited for text classification tasks, combined with various text vectorization methods to transform raw text into numerical features.

## Objectives

- Build a robust machine learning pipeline for binary text classification (real vs. fake news).
- Compare the effectiveness of different text preprocessing and feature extraction techniques.
- Provide a reproducible, well-documented solution that can be extended for real-world applications.
- Demonstrate the application of natural language processing (NLP) in combating fake news.

## Methodology

The project follows a structured approach:

1. **Data Acquisition and Exploration**: Load and analyze the `fake_or_real_news.csv` dataset, which includes news article texts and their corresponding labels.
2. **Data Preprocessing**: Clean the data by handling missing values, selecting relevant columns, and ensuring label consistency.
3. **Feature Engineering**: Apply text vectorization techniques to convert textual data into numerical vectors:
   - **Bag-of-Words (CountVectorizer)**: Counts word frequencies, creating sparse matrices.
   - **TF-IDF (Term Frequency-Inverse Document Frequency)**: Weighs word importance based on frequency and rarity across documents.
   - **N-gram TF-IDF**: Extends TF-IDF to include word sequences (n-grams) for better context capture.
4. **Model Training and Evaluation**: Train Multinomial Naive Bayes models on each vectorized dataset, then evaluate using metrics like accuracy, precision, recall, and F1-score.
5. **Comparison and Analysis**: Compare model performances to identify the most effective approach for fake news detection.

## Requirements

- Python 3.7+
- pandas (for data manipulation)
- scikit-learn (for machine learning and text processing)

## Installation

1. Clone or download the project repository.
2. Ensure Python 3.7 or higher is installed.
3. Create a virtual environment (optional but recommended):
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Place the `fake_or_real_news.csv` dataset in the project root directory.
2. Launch Jupyter Notebook or JupyterLab:
   ```
   jupyter notebook
   ```
3. Open `Real-Fake news detection.ipynb`.
4. Execute cells sequentially to run the complete analysis, from data loading to model evaluation.

## Dataset Description

The project uses the `fake_or_real_news.csv` dataset, which contains:

- **text**: The full content of news articles.
- **label**: Binary classification labels ('REAL' or 'FAKE').

Ensure the dataset is preprocessed if needed, but the notebook handles basic cleaning. For best results, use a balanced dataset with diverse news sources.

## Results and Performance

The notebook provides detailed evaluation for each model:

- **Bag-of-Words Model**: Baseline performance using simple word counts.
- **TF-IDF Model**: Improved weighting for better feature representation.
- **N-gram TF-IDF Model**: Enhanced context awareness through multi-word phrases.

Typical results show accuracies ranging from 80-95%, depending on dataset quality and preprocessing. Confusion matrices and classification reports offer insights into model strengths (e.g., high precision for fake news detection) and areas for improvement.

## Key Insights

- N-gram approaches often outperform single-word methods by capturing linguistic context.
- Data quality and preprocessing significantly impact model accuracy.
- Naive Bayes provides a fast, interpretable solution suitable for deployment in resource-constrained environments.

## Future Work

- Integrate advanced NLP techniques like word embeddings (Word2Vec, BERT).
- Expand to multi-class classification (e.g., satire, opinion, factual).
- Develop a web interface for user-friendly fake news checking.
- Incorporate real-time data streams for continuous learning.

## Contributing

Contributions are welcome! Please fork the repository, make improvements, and submit a pull request. Ensure code is well-documented and tested.

## License

This project is open-source under the MIT License. Feel free to use and modify for educational or commercial purposes.

## Acknowledgments

- Dataset source: Adapted from publicly available fake news datasets.
- Libraries: Thanks to the scikit-learn and pandas communities for powerful, accessible tools.
