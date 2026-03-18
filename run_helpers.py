import numpy as np
import torch
import torch.nn as nn
import pickle


def load_vocab_and_embeddings(vocab_path, embeddings_path):
    '''
    Loads vocabulary list and embeddings matrix from specified files
    
    :param vocab_path: path to the file storing vocabulary list
    :param embeddings_path: path to the file storing embeddings matrix
    '''
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    W = np.load(embeddings_path) # loading the embedded words
    print("Loaded vocab size : ", len(vocab))
    print("Embedding matrix shape: ", W.shape)
    return vocab, W

def create_positional_encodings(max_length, embedding_d, device):
    '''
    Creates positional encoding for tokens for sequences of length max_length
    and token dimension of embedding_d
    
    :param max_length: maximum length of a sequence in the dataset
    :param embedding_d: embedding dimension
    :param device: device to allocate the tensors to
    '''
    pos_encodings = torch.zeros(max_length, embedding_d, device=device)
    positions =  torch.arange(max_length, device=device).float().unsqueeze(1)
    indices = torch.arange(0, embedding_d, 2, device=device).float()
    divider = torch.tensor(10000.0, device=device) ** (indices / embedding_d)

    pos_encodings[:, ::2] = torch.sin(positions / divider)
    pos_encodings[:, 1::2] = torch.cos(positions / divider)

    return pos_encodings


class EncoderClassifier(nn.Module):
    '''
    Encoder classifier model, inherits from nn.Module
    '''
    def __init__(self, d, n_head, mlp_hidden_d, max_seq_len, n_transformer_blocks, add_class_token, device):
        '''
        Create instance of encoder classifier model
        
        :param d: embedding dimension of input tokens
        :param n_head: number of heads in multiheaded self-attention
        :param mlp_hidden_d: dimension of feedforward layer in encoder blocks
        :param max_seq_len: maximum legth of sequence the model can treat, used to create position encodings
        :param n_transformer_blocks: number of encoder layers
        :param add_class_token: If true then an extra learnable token is added to the input sequences and is used for classification
        :param device: device to allocate ressources to
        '''
        super().__init__()

        self.class_token = None

        self.add_class_token = add_class_token

        if add_class_token:
          # add 1 to sequence length
          max_seq_len += 1
          # Learnable classification token
          self.class_token = nn.Parameter(torch.rand(1, d))

        self.positional_encodings = create_positional_encodings(max_seq_len, d, device)

        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, n_head, batch_first=True, dim_feedforward=mlp_hidden_d), n_transformer_blocks)

        self.classifier = nn.Linear(d, 1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, original_lengths, device):
        '''
        Forward pass, defines model architecture
        
        :param x: input batch
        :param original_lengths: lengths of input sequences prior to padding
        :param device: device to allocate ressources to
        '''

        n = x.shape[0]

        # Add classification token to the input.
        if self.add_class_token:
          class_token = self.class_token.unsqueeze(0)
          x = torch.cat((class_token.expand(n, -1, -1), x), dim=1)

        l = x.shape[1]

        mask = torch.arange(l, device=device).expand(n, l) >= original_lengths.unsqueeze(1) + self.add_class_token


        position_enc_out = x + self.positional_encodings[:l, :]


        encoder_out = self.encoder(position_enc_out, src_key_padding_mask=mask)


        classifier_out = self.classifier(encoder_out[:, 0])

        return self.sigmoid(classifier_out)
    


def tweet_to_embedings(tweet, vocab, embedings, device):
    '''
    Transforms a tweet (string) to a sequence of tokens using the vocabulary and word embeddings
    
    :param tweet: input text, words and ponctuation are separated by whitespaces
    :param vocab: vocabulary list
    :param embedings: embedding matrix
    :param device: device to allocate tensors to
    '''
    words = tweet.split()
    transformed_tokens = []
    d = embedings.shape[1]
    for w in words:
        if w in vocab:
            transformed_tokens.append(torch.tensor(embedings[vocab[w]], dtype=torch.float32, device=device))

    seq_len = len(transformed_tokens)
    if(seq_len > 0):
        return torch.stack(transformed_tokens), seq_len
    else:
        # as the encoder model requiress at least one unmasked token
        # In the rare case that no word form the tweet was in the vocabulary
        # Output a zero token and sequence length of 1 
        return torch.zeros(1, d), 1


def load_test_data(vocab, embeddings, test_set_path, device):
    '''
    Loads test data (unlabeled tweets) from specified file
    Transforms twets to sequences of tokens and adds padding to uniformize length
    
    :param vocab: vocabulary list
    :param embeddings: embedding matrix
    :param test_set_path: path to the file storing test data
    :param device: device to allocate tensors to
    '''
    ids = []
    embedded_tweets = []
    max_length = 0

    print(f"Reading test tweets from {test_set_path}...")
    with open(test_set_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if "," not in line:
                continue

            id_str, tweet = line.split(",", 1)
            ids.append(int(id_str))
            embedded_seq, seq_len = tweet_to_embedings(tweet, vocab, embeddings, device)
            embedded_tweets.append(embedded_seq)
            if seq_len > max_length:
                    max_length = seq_len

    tweets_padded = []
    lengths = []

    # pad inputs to same size
    for input in embedded_tweets:
        length = input.shape[0]
        lengths.append(length)

        tweets_padded.append(nn.functional.pad(input, (0, 0, 0, max_length - length)))


    x = torch.stack(tweets_padded)
    lengths = torch.tensor(lengths, device=device)


    return np.array(ids, dtype=np.int64), x, lengths