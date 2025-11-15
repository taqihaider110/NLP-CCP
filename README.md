# NLP Sentiment Analysis Project

This repository contains a Natural Language Processing (NLP) project aimed at sentiment analysis of Amazon product reviews. The project uses two popular machine learning models: **Logistic Regression** and **Support Vector Machine (SVM)** to predict the sentiment (Positive, Neutral, Negative) of product reviews.

## Models

- **Logistic Regression**: A linear model used for binary classification that works well for text data.
- **SVM**: A more powerful model, particularly good for high-dimensional data such as text. Note that training the SVM model may take significant time, especially on large datasets.

Since training these models, particularly SVM, can be time-consuming, **pre-trained models are provided** as `.pkl` files. These models have been trained on the dataset and can be directly used in the application.

## Files Provided

The repository includes the following files:

- **Pre-trained Model Files** (`.pkl`):
    - `log_reg_model.pkl`: Pre-trained Logistic Regression model
    - `svm_model.pkl`: Pre-trained Support Vector Machine model
    - `vectorized_data.pkl`: The vectorizer used to transform the text data (TfidfVectorizer)

- **Dataset**:
    - The dataset is provided in the link below if you wish to retrain the models or experiment further.

## Setup

1. **Clone the Repository**:
   - Clone this repository to your local machine using the following command:
     ```bash
     git clone https://github.com/taqihaider110/NLP-CCP.git
     ```

2. **Install Required Libraries**:
   - Install the necessary Python libraries using the `requirements.txt` file:
     ```bash
     pip install -r requirements.txt
     ```

3. **Download the Dataset and Pre-trained Models**:
   - The models and dataset are available for download via Google Drive:
     - [Download Models and Dataset](https://drive.google.com/drive/folders/1SJa0laDqY6e51jGRQySst0QDYQZR_PP-?usp=sharing)
   - Once downloaded, place the **.pkl** files and the dataset in the root directory of this project.

4. **Run the Application**:
   - To run the Streamlit app and test the sentiment analysis functionality, use the following command:
     ```bash
     streamlit run app.py
     ```
   - This will launch the application, and you can start entering review texts for sentiment prediction.

## Training the Models (Optional)

If you want to retrain the models instead of using the provided pre-trained `.pkl` files, follow the steps below:

1. **Prepare the Dataset**  
   - Download the dataset from the provided Google Drive link.
   - Place it in the root folder of the project or update the file path inside the notebook.

2. **Train the Models Using the Jupyter Notebook**  
   - Open **`NLPProject.ipynb`** (included in this repository).
   - The notebook contains the full pipeline:
     - Importing required libraries  
     - Data cleaning and preprocessing  
     - NLP techniques (tokenization, stopword removal, lemmatization)  
     - WordCloud generation  
     - Handling class imbalance  
     - Model training (Logistic Regression and SVM)  
     - Saving trained models as `.pkl` files  

3. **Required Libraries for Training**  
   The notebook uses several NLP/ML/Visualization libraries. If you plan to retrain models, install the following:

   ```bash
   pip install -r requirements.txt

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- The dataset used in this project is publicly available on Kaggle. Special thanks to the community for providing such resources.
- The model training and evaluation scripts were developed as part of a university assignment on sentiment analysis.

---

Feel free to open an issue or create a pull request if you encounter any issues or have improvements to suggest.
