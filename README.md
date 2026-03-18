# Neural Architectures for Tweet Sentiment Analysis: A Comparative Study

## Project overview

This work is part of the second project of CS-433, text sentiment classification.

We have implemented four neural network architectures that perform binary classification on a dataset from Twitter. The goal was to compare three models suited for natural language processing (CNN, LSTM, encoder only transformer), to a baseline MLP model. After evaluating the models we chose the best one to make predictions on a test set and submit the results to aicrowd.

## Eternal Libraries

In addition to modules from the standard library (pickle, csv, collections, pathlib) we used the following external libraries:

* [NumPy](https://numpy.org/) for vector operations
* [PyTorch](https://pytorch.org/) for ML models training and evaluation
* [Matplotlib](https://matplotlib.org/) for vizualization
* [SciPy](https://scipy.org/) used in provided file to create word embeddings

## File structure

The top level directory contains the following folders and files :

* *models* groups files implementing the models in our project as well as the code necessary to train them :
  * *CNN.py*
  * *EncoderClassifier.ipynb*
  * *LSTM.ipynb*
  * *MLP.ipynb*
* *vocab_embeddings* contains vocabulary and embedding files that are needed in order to preprocess the dataset before applying the models, these were generated using provided code present in *vocab_embeddings_generation* :
  * *embeddings20.npy*
  * *embeddings100.npy*
  * *vocab.pkl*
* *vocab_embeddings_generation* files provided in the project template, used to generate the vocabulary and embeddings from the training dataset :
  * *build_vocab.sh*
  * *cooc.py*
  * *cut_vocab.sh*
  * *glove_solution.py*
  * *pickle_vocab.py*
* *run_helpers.py* helper functions for *run.py*
* *run.py* script to produce the aicrowd submission, using trainedEncoderClassifier.pt to load a model that was trained previously
* *trainedEncoderClassifier.pt*

## Models

### MLP

The multilayer perceptron is our baseline model for this project. It is not particularly well suited for natural language processing as it operates on fixed-size input representations. Thus, to classify sequences, the bag of words model was used (representing the sequence by averaging its tokens) which implies that the model does not consider word order or temporal dependencies, greatly limiting its performance for text classification.
It is however the simplest model used in this analysis, benefitting from fast training times and ease of implementation.

### CNN

The convolutional neural network is our first model that can capture local iterdependencies between adjacent tokens. CNNs were originally designed for image processing, but have been shown to be very effective at text classification as well. This model also requires fixed length sequences, so padding and truncation were used to standardise the input length.
Compared to recurrent models, CNNs are highely parallelizable and thus are faster to train.

### LSTM

Long Short-Term Memory is a recurrent neural network (RNN) model. These are well-suited for text processing due to their ability to capture sequential dependencies in short text. Compared to CNNs it doesn't suffer from a fixed context window and can thus better learn grammatical dependencies. The LSTM model treats a sequence one token at a time, so it doesn't strictly require fixed length sequences. However sequences of the same batch still need to be of the same length so padding and truncation were used.
As the model leverages reccurency, it can have a relatively small number of parameters, however it has trouble effectively processing long inputs and is not very parallelizable.

### Encoder based classifier

The encoder based classifier utilizes the transformer architecture present in the currently most popular natural language processing models, like BERT for example. The model builds a latent in-context representation of the input tokens that is fed to a simple classifier. It uses encoder layers that implement multiheaded self-attention to build said representation. Self-attention does not account for the token order of the input, so it is necessary to add positional encoding to the tokens before passing the sequence to the ecoder layers. This model can handle variable length sequences, but requires all sequences of a given batch to have the same length. We used padding to extend every sequence to the longest one present in the batch and added a mask to the self attention computation to ignore padding tokens. The classifier input is a single token encoded to represent the sequence sentiment. This token can either be the first token of the input sequence, or an extra token appended to the sequence that the model can learn as a parameter.
Tranformer models have a very high representation power, are well suited for text processing, and highely parallelizable. They are however very complex, often containing a large number of parameters. Thus, they require a big dataset to train on to avoid overfitting. These factors lead to a long training duration.

## Pipeline

### Data

The dataset comes from Twitter and is composed of tweets from which emojis were removed. These emojis were used to label the tweets as expressing positive or negative sentiment.

Due to its large size, the dataset is not included in this repository. It is downloadable on [aicrowd](https://www.aicrowd.com/challenges/epfl-ml-text-classification/dataset_files), the downloaded folder *twitter-datasets* contains (a full and a partial) training dataset of positive and negative tweets, and a test set. All tweets are already tokenized (words and punctuation are properly separated by a whitespace). Add the *twitter-datasets* folder to the top level directory of the project.

Adjust the file paths in *MLP.ipynb*, *CNN.py*, *LSTM.ipynb* and *EncoderClassifier.ipynb* according to the dataset size desired for training.

### Data representation

Tweets are represented by sequences of tokens (vectors). To create this representation, we first need to establish a vocabulary of tokens present in the dataset. We can then create token embeddings by training a GloVe model using the coccurrence matrix of the vocabulary tokens.

The resulting files *vocab.pkl*, *embeddings20.npy* (embedding dimension = 20), and *embeddings100.npy* (embedding dimension = 100) are included in the repository. To generate them we followed the steps described in the project description using the provided *build_vocab.sh*, *cut_vocab.sh*, *pickle_vocab.py*, *cooc.py*, and *glove_solution.py* files.
To reproduce the generated files move all files from *vocab_embeddings_generation* to the top level directory, then run the following commands:

```bash
build_vocab.sh
cut_vocab.sh
python3 pickle_vocab.py
python3 cooc.py
python3 glove_solution.py
```

### Training and evaluation

The files *MLP.ipynb*, *CNN.py*, *LSTM.ipynb* and *EncoderClassifier.ipynb* contain code to train and evaluate the respective models.
Adjust the path to the word embedding file according to the token embedding dimension desired for training. Each model is trained on a train set and accuracy is evaluated on a validation set at every training epoch. Batch size, learning rate, and the number of training epochs is adjustable for every model.

### Prediction

We used the best model to predict on the test set in *run.py*. To facilitate reproductibility the trained model is included in the repo in the file *trainedEncoderClassifier.pt* and is used to create the aicrowd submission. The submission gets a score of 0.86 on Aicrowd. We got a slightly better score of 0.866 using the LSTM model. To reproduce that score please follow the instructions in LSTM.ipynb.

---

## Authors

Ljubomir Ceranic

Rouzbeh Jeiranzadeh

Ondrej Zedka
