```python
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
                        "wordcloud", "gensim", "gradio", "-q"])
```

    
    [1m[[0m[34;49mnotice[0m[1;39;49m][0m[39;49m A new release of pip is available: [0m[31;49m26.0.1[0m[39;49m -> [0m[32;49m26.1.1[0m
    [1m[[0m[34;49mnotice[0m[1;39;49m][0m[39;49m To update, run: [0m[32;49mpip install --upgrade pip[0m





    0



# Part III - Language Tasks
## Text Classification using RNN on News Headlines

Dataset: news_category.csv (headline, category)  
Task: predict the category of a news headline using 3 different RNN models

## Imports and Setup


```python
import os
import re
import json
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, SimpleRNN, LSTM, Dense, Dropout,
    Bidirectional, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from gensim.models import Word2Vec

warnings.filterwarnings('ignore')
print('All libraries imported successfully.')
```

    WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
    I0000 00:00:1778315421.083185   23954 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
    I0000 00:00:1778315421.895287   23954 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
    To enable the following instructions: AVX2 AVX_VNNI FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
    WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
    I0000 00:00:1778315434.067523   23954 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.


    All libraries imported successfully.



```python
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
print('NLTK resources ready.')
```

    NLTK resources ready.



```python
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print('Memory growth enabled')
    except RuntimeError as e:
        print(e)

print('GPU Available:', len(gpus) > 0)
print('GPU Devices :', gpus)
```

    Memory growth enabled
    GPU Available: True
    GPU Devices : [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]



```python
import os

_nb_dir = os.path.join(os.getcwd(), 'assessment-2')
if os.path.isdir(_nb_dir):
    os.chdir(_nb_dir)
elif os.path.basename(os.getcwd()) != 'assessment-2':
    # try current dir and parent in case we launched jupyter from the wrong folder
    for _p in [os.getcwd(),
               os.path.join(os.getcwd(), '..', 'assessment-2')]:
        if os.path.exists(os.path.join(_p, 'data', 'news_category.csv')):
            os.chdir(_p)
            break

print('Working directory:', os.getcwd())
assert os.path.exists('./data/news_category.csv'), \
    f'Still cannot find data file in {os.getcwd()}'
```

    Working directory: /mnt/d/sem-6/ai/assesment/assessment-2


# Part 1 - Text Preprocessing, Tokenization and Padding

## Loading the Dataset


```python
df = pd.read_csv('./data/news_category.csv')
print(f'Shape   : {df.shape}')
print(f'Columns : {df.columns.tolist()}')
df.head(10)
```

    Shape   : (11025, 2)
    Columns : ['headline', 'category']





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>headline</th>
      <th>category</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>How A New Documentary Captures The Complexity ...</td>
      <td>CULTURE &amp; ARTS</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Twitch Bans Gambling Sites After Streamer Scam...</td>
      <td>TECH</td>
    </tr>
    <tr>
      <th>2</th>
      <td>'Reboot' Is A Clever And Not Too Navel-Gazey L...</td>
      <td>CULTURE &amp; ARTS</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Maury Wills, Base-Stealing Shortstop For Dodge...</td>
      <td>SPORTS</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Las Vegas Aces Win First WNBA Title, Chelsea G...</td>
      <td>SPORTS</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Meet Alex Aster, The TikToker Changing The Pub...</td>
      <td>CULTURE &amp; ARTS</td>
    </tr>
    <tr>
      <th>6</th>
      <td>TikTok Search Results Riddled With Misinformat...</td>
      <td>TECH</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Boston Marathon To Make Race More Inclusive Fo...</td>
      <td>SPORTS</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Anthony Varvaro, MLB Pitcher Turned Transit Co...</td>
      <td>SPORTS</td>
    </tr>
    <tr>
      <th>9</th>
      <td>How Ani Liu Is Brilliantly Disguising Her Art ...</td>
      <td>CULTURE &amp; ARTS</td>
    </tr>
  </tbody>
</table>
</div>



### Data Overview


```python
print('Data Types:')
print(df.dtypes)
print('\nNull Values:')
print(df.isnull().sum())
print(f'\nTotal Samples: {len(df):,}')
```

    Data Types:
    headline    str
    category    str
    dtype: object
    
    Null Values:
    headline    0
    category    0
    dtype: int64
    
    Total Samples: 11,025



```python
print('Category Distribution:')
print(df['category'].value_counts())

category_counts = df['category'].value_counts()
plt.figure(figsize=(10, 5))
plt.bar(category_counts.index, category_counts.values, color='steelblue', edgecolor='black')
plt.xticks(rotation=45, ha='right')
plt.title('News Category Distribution')
plt.xlabel('Category')
plt.ylabel('Number of Headlines')
plt.tight_layout()
plt.show()
```

    Category Distribution:
    category
    SPORTS            5077
    TECH              2104
    MONEY             1756
    CULTURE & ARTS    1074
    EDUCATION         1014
    Name: count, dtype: int64



    
![png](LanguageTasks_files/LanguageTasks_12_1.png)
    


## Text Cleaning

steps applied to each headline before tokenizing:
1. lowercase everything
2. expand contractions (e.g. don't -> do not)
3. strip URLs, @mentions, #hashtags, and numbers
4. remove stopwords
5. lemmatize each word to its base form


```python
CONTRACTIONS = {
    "don't": 'do not',    "doesn't": 'does not',  "didn't": 'did not',
    "won't": 'will not',  "can't": 'cannot',       "couldn't": 'could not',
    "shouldn't": 'should not', "wouldn't": 'would not', "isn't": 'is not',
    "aren't": 'are not',  "wasn't": 'was not',     "weren't": 'were not',
    "i'm": 'i am',        "i've": 'i have',        "i'll": 'i will',
    "i'd": 'i would',     "you're": 'you are',     "you've": 'you have',
    "you'll": 'you will', "he's": 'he is',         "she's": 'she is',
    "it's": 'it is',      "we're": 'we are',       "they're": 'they are',
    "they've": 'they have', "they'll": 'they will', "that's": 'that is',
    "there's": 'there is', "here's": 'here is',    "let's": 'let us',
    "what's": 'what is',  "who's": 'who is',       "n't": ' not'
}

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def expand_contractions(text):
    for contraction, expansion in CONTRACTIONS.items():
        text = text.replace(contraction, expansion)
    return text


def clean_text(text):
    text = str(text).lower()
    text = expand_contractions(text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(w)
        for w in tokens
        if w not in stop_words and len(w) > 1
    ]
    return ' '.join(tokens)


df['cleaned_headline'] = df['headline'].apply(clean_text)
print('Sample cleaned headlines:')
for i in range(5):
    print(f'\nOriginal : {df["headline"].iloc[i]}')
    print(f'Cleaned  : {df["cleaned_headline"].iloc[i]}')
```

    Sample cleaned headlines:
    
    Original : How A New Documentary Captures The Complexity Of Being A Child Of Immigrants
    Cleaned  : new documentary capture complexity child immigrant
    
    Original : Twitch Bans Gambling Sites After Streamer Scams Folks Out Of $200,000
    Cleaned  : twitch ban gambling site streamer scam folk
    
    Original : 'Reboot' Is A Clever And Not Too Navel-Gazey Look Inside TV Reboots
    Cleaned  : reboot clever navelgazey look inside tv reboots
    
    Original : Maury Wills, Base-Stealing Shortstop For Dodgers, Dies At 89
    Cleaned  : maury will basestealing shortstop dodger dy
    
    Original : Las Vegas Aces Win First WNBA Title, Chelsea Gray Named MVP
    Cleaned  : la vega ace win first wnba title chelsea gray named mvp


## Visualizing Cleaned Data


```python
all_text = ' '.join(df['cleaned_headline'].values)

wordcloud = WordCloud(
    width=1200, height=500, background_color='white',
    max_words=150, colormap='viridis'
).generate(all_text)

plt.figure(figsize=(15, 6))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud of Cleaned News Headlines', fontsize=16)
plt.tight_layout()
plt.show()
```


    
![png](LanguageTasks_files/LanguageTasks_16_0.png)
    



```python
all_words = all_text.split()
word_freq = Counter(all_words)
top_20 = word_freq.most_common(20)
words, counts = zip(*top_20)

plt.figure(figsize=(12, 5))
plt.bar(words, counts, color='steelblue', edgecolor='black')
plt.xticks(rotation=45, ha='right')
plt.title('Top 20 Most Frequent Words in Cleaned Headlines')
plt.xlabel('Word')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()
```


    
![png](LanguageTasks_files/LanguageTasks_17_0.png)
    



```python
categories = df['category'].unique()
n_cats = len(categories)
cols = min(n_cats, 4)
rows = (n_cats + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
axes = np.array(axes).flatten()

for ax, cat in zip(axes, categories):
    cat_text = ' '.join(df[df['category'] == cat]['cleaned_headline'].values)
    wc = WordCloud(width=400, height=300, background_color='white', max_words=50).generate(cat_text)
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(cat, fontsize=10, fontweight='bold')
    ax.axis('off')

for ax in axes[n_cats:]:
    ax.axis('off')

plt.suptitle('Word Clouds per Category', fontsize=14)
plt.tight_layout()
plt.show()
```


    
![png](LanguageTasks_files/LanguageTasks_18_0.png)
    


## Label Encoding


```python
le = LabelEncoder()
df['label'] = le.fit_transform(df['category'])

num_classes = len(le.classes_)
class_names = le.classes_

print(f'Number of classes: {num_classes}')
print('\nClass mapping:')
for i, cls in enumerate(class_names):
    print(f'  {i}: {cls}')
```

    Number of classes: 5
    
    Class mapping:
      0: CULTURE & ARTS
      1: EDUCATION
      2: MONEY
      3: SPORTS
      4: TECH


## Tokenization and Padding


```python
X = df['cleaned_headline'].values
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f'Training samples : {len(X_train):,}')
print(f'Testing samples  : {len(X_test):,}')
```

    Training samples : 8,820
    Testing samples  : 2,205



```python
VOCAB_SIZE = 10000

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)

train_sequences = tokenizer.texts_to_sequences(X_train)
test_sequences  = tokenizer.texts_to_sequences(X_test)

print(f'Vocabulary size   : {len(tokenizer.word_index):,}')
print(f'\nSample headline  : {X_train[0]}')
print(f'Encoded sequence  : {train_sequences[0]}')
```

    Vocabulary size   : 12,036
    
    Sample headline  : need know apple fbi showdown dc
    Encoded sequence  : [63, 66, 12, 366, 2124, 775]



```python
seq_lengths = [len(s) for s in train_sequences]
MAX_LEN = int(np.percentile(seq_lengths, 95))

print('Sequence Length Stats:')
print(f'  Min    : {min(seq_lengths)}')
print(f'  Mean   : {np.mean(seq_lengths):.1f}')
print(f'  Median : {np.median(seq_lengths):.1f}')
print(f'  95th % : {MAX_LEN}  <- used as MAX_LEN')
print(f'  Max    : {max(seq_lengths)}')

plt.figure(figsize=(10, 4))
plt.hist(seq_lengths, bins=30, edgecolor='black', color='steelblue')
plt.axvline(MAX_LEN, color='red', linestyle='--', linewidth=2,
            label=f'95th percentile = {MAX_LEN}')
plt.title('Distribution of Sequence Lengths (Training Set)')
plt.xlabel('Sequence Length')
plt.ylabel('Count')
plt.legend()
plt.tight_layout()
plt.show()
```

    Sequence Length Stats:
      Min    : 1
      Mean   : 6.9
      Median : 7.0
      95th % : 11  <- used as MAX_LEN
      Max    : 18



    
![png](LanguageTasks_files/LanguageTasks_24_1.png)
    



```python
X_train_pad = pad_sequences(train_sequences, maxlen=MAX_LEN, padding='post', truncating='post')
X_test_pad  = pad_sequences(test_sequences,  maxlen=MAX_LEN, padding='post', truncating='post')

print(f'Padded train shape : {X_train_pad.shape}')
print(f'Padded test shape  : {X_test_pad.shape}')
print(f'\nSample padded sequence: {X_train_pad[0]}')
```

    Padded train shape : (8820, 11)
    Padded test shape  : (2205, 11)
    
    Sample padded sequence: [  63   66   12  366 2124  775    0    0    0    0    0]


# Part 2 - Model Building

3 models to compare:
1. Model 1 - SimpleRNN with trainable Embedding
2. Model 2 - LSTM with trainable Embedding
3. Model 3 - LSTM using pretrained Word2Vec embeddings (frozen weights)


```python
EMBED_DIM = 128   # increased from 64 for richer word representations
```

## Model 1 - SimpleRNN


```python
rnn_model = Sequential(name='SimpleRNN_Model')
rnn_model.add(Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, input_length=MAX_LEN))
rnn_model.add(SimpleRNN(128, return_sequences=True, recurrent_dropout=0.2))
rnn_model.add(Dropout(0.3))
rnn_model.add(SimpleRNN(64, return_sequences=False))
rnn_model.add(Dropout(0.3))
rnn_model.add(Dense(128, activation='relu'))
rnn_model.add(BatchNormalization())
rnn_model.add(Dropout(0.3))
rnn_model.add(Dense(num_classes, activation='softmax'))

rnn_model.summary()
```

    I0000 00:00:1778315447.456756   23954 gpu_device.cc:2043] Created device /job:localhost/replica:0/task:0/device:GPU:0 with 5560 MB memory:  -> device: 0, name: NVIDIA GeForce RTX 4060 Laptop GPU, pci bus id: 0000:01:00.0, compute capability: 8.9



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "SimpleRNN_Model"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ embedding (<span style="color: #0087ff; text-decoration-color: #0087ff">Embedding</span>)           │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ simple_rnn (<span style="color: #0087ff; text-decoration-color: #0087ff">SimpleRNN</span>)          │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)               │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ simple_rnn_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">SimpleRNN</span>)        │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                   │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization             │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>



## Model 2 - LSTM


```python
lstm_model = Sequential(name='LSTM_Model')
lstm_model.add(Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, input_length=MAX_LEN))
lstm_model.add(Bidirectional(LSTM(128, return_sequences=True, recurrent_dropout=0.2)))
lstm_model.add(Dropout(0.3))
lstm_model.add(Bidirectional(LSTM(64, return_sequences=False, recurrent_dropout=0.2)))
lstm_model.add(Dropout(0.3))
lstm_model.add(Dense(128, activation='relu'))
lstm_model.add(BatchNormalization())
lstm_model.add(Dropout(0.3))
lstm_model.add(Dense(num_classes, activation='softmax'))

lstm_model.summary()
```


<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "LSTM_Model"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ embedding_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Embedding</span>)         │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ bidirectional (<span style="color: #0087ff; text-decoration-color: #0087ff">Bidirectional</span>)   │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ bidirectional_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Bidirectional</span>) │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_1           │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_5 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>



## Model 3 - LSTM + Word2Vec (frozen)


```python
tokenized_corpus = [text.split() for text in X_train]

w2v_model = Word2Vec(
    sentences=tokenized_corpus,
    vector_size=EMBED_DIM,   # must match EMBED_DIM
    window=7,                # wider context window
    min_count=1,
    workers=4,
    epochs=30,               # more training passes
    sg=1                     # skip-gram: better for rare words
)

print(f'Word2Vec vocabulary size: {len(w2v_model.wv):,}')
print(f'Embedding dimension     : {w2v_model.wv.vector_size}')
```

    Word2Vec vocabulary size: 12,035
    Embedding dimension     : 128



```python
word_index = tokenizer.word_index
embedding_matrix = np.zeros((VOCAB_SIZE, EMBED_DIM))

hits, misses = 0, 0
for word, idx in word_index.items():
    if idx >= VOCAB_SIZE:
        continue
    if word in w2v_model.wv:
        embedding_matrix[idx] = w2v_model.wv[word]
        hits += 1
    else:
        misses += 1

print(f'Embedding matrix shape : {embedding_matrix.shape}')
print(f'Words covered          : {hits:,} ({hits / (hits + misses + 1e-9):.1%})')
print(f'Words missing          : {misses:,}')
```

    Embedding matrix shape : (10000, 128)
    Words covered          : 9,998 (100.0%)
    Words missing          : 1



```python
lstm_w2v_model = Sequential(name='LSTM_Word2Vec_Model')
lstm_w2v_model.add(
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBED_DIM,
        input_length=MAX_LEN,
        weights=[embedding_matrix],
        trainable=False
    )
)
lstm_w2v_model.add(Bidirectional(LSTM(128, return_sequences=True, recurrent_dropout=0.2)))
lstm_w2v_model.add(Dropout(0.3))
lstm_w2v_model.add(Bidirectional(LSTM(64, return_sequences=False, recurrent_dropout=0.2)))
lstm_w2v_model.add(Dropout(0.3))
lstm_w2v_model.add(Dense(128, activation='relu'))
lstm_w2v_model.add(BatchNormalization())
lstm_w2v_model.add(Dropout(0.3))
lstm_w2v_model.add(Dense(num_classes, activation='softmax'))

lstm_w2v_model.summary()
```


<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "LSTM_Word2Vec_Model"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ embedding_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Embedding</span>)         │ ?                      │     <span style="color: #00af00; text-decoration-color: #00af00">1,280,000</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ bidirectional_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Bidirectional</span>) │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_6 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ bidirectional_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Bidirectional</span>) │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_7 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_2           │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_8 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ ?                      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_5 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ ?                      │   <span style="color: #00af00; text-decoration-color: #00af00">0</span> (unbuilt) │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,280,000</span> (4.88 MB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,280,000</span> (4.88 MB)
</pre>



# Part 3 - Training and Evaluation


```python
os.makedirs('models', exist_ok=True)
os.makedirs('history', exist_ok=True)

# compute class weights to handle any class imbalance
class_weights_arr = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights_arr))
print('Class weights:', {le.classes_[k]: f'{v:.3f}' for k, v in class_weight_dict.items()})

histories = {}

models_config = {
    'Simple RNN':      rnn_model,
    'LSTM':            lstm_model,
    'LSTM + Word2Vec': lstm_w2v_model,
}

for name, model in models_config.items():
    safe_name = name.lower().replace(' ', '_').replace('+', 'plus').replace('2', 'two')

    early_stop = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    checkpoint = ModelCheckpoint(
        f'models/{safe_name}_best.keras',
        monitor='val_accuracy', save_best_only=True, verbose=0
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1
    )

    print(f"\n{'='*50}\n  Training: {name}\n{'='*50}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    start = time.time()
    history = model.fit(
        X_train_pad, y_train,
        validation_split=0.1,
        epochs=30,
        batch_size=64,
        class_weight=class_weight_dict,
        callbacks=[early_stop, checkpoint, reduce_lr],
        verbose=1
    )
    elapsed = time.time() - start
    print(f'Time: {elapsed:.0f}s  |  Epochs run: {len(history.history["loss"])}/30')

    histories[name] = history.history
    model.save(f'models/{safe_name}.keras')
    with open(f'history/{safe_name}_history.json', 'w') as f:
        json.dump(history.history, f)

print('\nAll models trained and saved.')
```

    Class weights: {'CULTURE & ARTS': '2.054', 'EDUCATION': '2.175', 'MONEY': '1.256', 'SPORTS': '0.434', 'TECH': '1.048'}
    
    ==================================================
      Training: Simple RNN
    ==================================================
    Epoch 1/30


    I0000 00:00:1778315452.577718   24256 service.cc:153] XLA service 0x7cfff00357c0 initialized for platform CUDA (this does not guarantee that XLA will be used). Devices:
    I0000 00:00:1778315452.577749   24256 service.cc:161]   StreamExecutor [0]: NVIDIA GeForce RTX 4060 Laptop GPU, Compute Capability 8.9 (Driver: 13.1.0; Runtime: 12.9.0; Toolkit: 12.5.0; DNN: 9.21.0)
    I0000 00:00:1778315452.666929   24256 dump_mlir_util.cc:269] disabling MLIR crash reproducer, set env var `MLIR_CRASH_REPRODUCER_DIRECTORY` to enable.
    I0000 00:00:1778315452.983930   24256 cuda_dnn.cc:461] Loaded cuDNN version 92100
    I0000 00:00:1778315454.023531   24256 dot_merger.cc:481] Merging Dots in computation: SimpleRNN_Model_1_simple_rnn_1_2_while_body_3264_grad_3608_const_0__.35.clone.clone.clone.clone.clone.clone.clone
    I0000 00:00:1778315454.024163   24256 dot_merger.cc:481] Merging Dots in computation: SimpleRNN_Model_1_simple_rnn_1_while_body_3123_grad_3845_const_0__.42.clone.clone.clone.clone.clone.clone.clone
    I0000 00:00:1778315454.024259   24256 dot_merger.cc:481] Merging Dots in computation: a_inference_one_step_on_data_4600__.45
    I0000 00:00:1778315454.146787   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315454.777443   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315455.103784   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315455.446907   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315455.757423   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315456.076977   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315456.573862   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315456.923954   24507 subprocess_compilation.cc:348] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_dot_2', 52 bytes spill stores, 36 bytes spill loads
    
    I0000 00:00:1778315456.988325   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315457.357252   24504 subprocess_compilation.cc:348] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_dot', 16 bytes spill stores, 16 bytes spill loads
    
    I0000 00:00:1778315457.417279   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315458.039151   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315458.449470   24256 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.


    [1m 25/125[0m [32m━━━━[0m[37m━━━━━━━━━━━━━━━━[0m [1m0s[0m 7ms/step - accuracy: 0.1993 - loss: 2.2056

    I0000 00:00:1778315461.942899   24256 device_compiler.h:208] Compiled cluster using XLA!  This line is logged at most once for the lifetime of the process.


    [1m119/125[0m [32m━━━━━━━━━━━━━━━━━━━[0m[37m━[0m [1m0s[0m 6ms/step - accuracy: 0.2176 - loss: 2.1083

    I0000 00:00:1778315463.050941   24252 dot_merger.cc:481] Merging Dots in computation: SimpleRNN_Model_1_simple_rnn_1_2_while_body_3264_grad_3608_const_0__.35.clone.clone.clone.clone.clone.clone.clone
    I0000 00:00:1778315463.051063   24252 dot_merger.cc:481] Merging Dots in computation: SimpleRNN_Model_1_simple_rnn_1_while_body_3123_grad_3845_const_0__.42.clone.clone.clone.clone.clone.clone.clone
    I0000 00:00:1778315463.051113   24252 dot_merger.cc:481] Merging Dots in computation: a_inference_one_step_on_data_4600__.45


    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 46ms/step - accuracy: 0.2187 - loss: 2.1022

    I0000 00:00:1778315467.978795   24252 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315469.050871   24252 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315469.452358   24934 subprocess_compilation.cc:348] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_MatMul_14', 12 bytes spill stores, 12 bytes spill loads
    
    I0000 00:00:1778315469.469879   24252 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315469.801379   24252 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315470.133568   24252 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315470.571673   24252 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778315470.908196   24952 subprocess_compilation.cc:348] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_MatMul_1_21', 12 bytes spill stores, 12 bytes spill loads
    


    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m21s[0m 80ms/step - accuracy: 0.2428 - loss: 1.9761 - val_accuracy: 0.3946 - val_loss: 1.4628 - learning_rate: 0.0010
    Epoch 2/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 7ms/step - accuracy: 0.4560 - loss: 1.4790 - val_accuracy: 0.6247 - val_loss: 1.0151 - learning_rate: 0.0010
    Epoch 3/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 6ms/step - accuracy: 0.6237 - loss: 1.1094 - val_accuracy: 0.6236 - val_loss: 1.1164 - learning_rate: 0.0010
    Epoch 4/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 8ms/step - accuracy: 0.7770 - loss: 0.7142 - val_accuracy: 0.7313 - val_loss: 0.9146 - learning_rate: 0.0010
    Epoch 5/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 7ms/step - accuracy: 0.8728 - loss: 0.4212 - val_accuracy: 0.7460 - val_loss: 0.9679 - learning_rate: 0.0010
    Epoch 6/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 8ms/step - accuracy: 0.9224 - loss: 0.2888 - val_accuracy: 0.7766 - val_loss: 0.8960 - learning_rate: 0.0010
    Epoch 7/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 7ms/step - accuracy: 0.9419 - loss: 0.2090 - val_accuracy: 0.7732 - val_loss: 0.9817 - learning_rate: 0.0010
    Epoch 8/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 6ms/step - accuracy: 0.9584 - loss: 0.1452 - val_accuracy: 0.7744 - val_loss: 1.0568 - learning_rate: 0.0010
    Epoch 9/30
    [1m118/125[0m [32m━━━━━━━━━━━━━━━━━━[0m[37m━━[0m [1m0s[0m 6ms/step - accuracy: 0.9694 - loss: 0.1105
    Epoch 9: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 8ms/step - accuracy: 0.9691 - loss: 0.1126 - val_accuracy: 0.7857 - val_loss: 1.0862 - learning_rate: 0.0010
    Epoch 10/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 7ms/step - accuracy: 0.9763 - loss: 0.0858 - val_accuracy: 0.7789 - val_loss: 1.1157 - learning_rate: 5.0000e-04
    Epoch 11/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 8ms/step - accuracy: 0.9850 - loss: 0.0585 - val_accuracy: 0.7925 - val_loss: 1.1243 - learning_rate: 5.0000e-04
    Epoch 12/30
    [1m124/125[0m [32m━━━━━━━━━━━━━━━━━━━[0m[37m━[0m [1m0s[0m 6ms/step - accuracy: 0.9871 - loss: 0.0524
    Epoch 12: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 7ms/step - accuracy: 0.9869 - loss: 0.0504 - val_accuracy: 0.7902 - val_loss: 1.1311 - learning_rate: 5.0000e-04
    Time: 31s  |  Epochs run: 12/30
    
    ==================================================
      Training: LSTM
    ==================================================
    Epoch 1/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m41s[0m 253ms/step - accuracy: 0.6478 - loss: 0.9730 - val_accuracy: 0.7449 - val_loss: 1.2258 - learning_rate: 0.0010
    Epoch 2/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m32s[0m 255ms/step - accuracy: 0.9099 - loss: 0.2998 - val_accuracy: 0.8118 - val_loss: 0.8143 - learning_rate: 0.0010
    Epoch 3/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m35s[0m 276ms/step - accuracy: 0.9603 - loss: 0.1296 - val_accuracy: 0.8209 - val_loss: 0.5332 - learning_rate: 0.0010
    Epoch 4/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m36s[0m 286ms/step - accuracy: 0.9678 - loss: 0.1088 - val_accuracy: 0.8107 - val_loss: 0.6157 - learning_rate: 0.0010
    Epoch 5/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m36s[0m 285ms/step - accuracy: 0.9820 - loss: 0.0629 - val_accuracy: 0.8322 - val_loss: 0.7047 - learning_rate: 0.0010
    Epoch 6/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 268ms/step - accuracy: 0.9828 - loss: 0.0513
    Epoch 6: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m34s[0m 275ms/step - accuracy: 0.9848 - loss: 0.0501 - val_accuracy: 0.8197 - val_loss: 0.8347 - learning_rate: 0.0010
    Epoch 7/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m36s[0m 291ms/step - accuracy: 0.9907 - loss: 0.0319 - val_accuracy: 0.8254 - val_loss: 0.7594 - learning_rate: 5.0000e-04
    Epoch 8/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m34s[0m 272ms/step - accuracy: 0.9963 - loss: 0.0187 - val_accuracy: 0.8311 - val_loss: 0.7515 - learning_rate: 5.0000e-04
    Epoch 9/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 270ms/step - accuracy: 0.9924 - loss: 0.0303
    Epoch 9: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m34s[0m 276ms/step - accuracy: 0.9955 - loss: 0.0213 - val_accuracy: 0.8231 - val_loss: 0.7823 - learning_rate: 5.0000e-04
    Time: 318s  |  Epochs run: 9/30
    
    ==================================================
      Training: LSTM + Word2Vec
    ==================================================
    Epoch 1/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m44s[0m 309ms/step - accuracy: 0.7126 - loss: 0.8402 - val_accuracy: 0.8152 - val_loss: 0.9775 - learning_rate: 0.0010
    Epoch 2/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m42s[0m 332ms/step - accuracy: 0.7808 - loss: 0.6816 - val_accuracy: 0.7993 - val_loss: 0.6858 - learning_rate: 0.0010
    Epoch 3/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m138s[0m 1s/step - accuracy: 0.7881 - loss: 0.6627 - val_accuracy: 0.7993 - val_loss: 0.6029 - learning_rate: 0.0010
    Epoch 4/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m130s[0m 1s/step - accuracy: 0.8021 - loss: 0.6086 - val_accuracy: 0.8039 - val_loss: 0.5875 - learning_rate: 0.0010
    Epoch 5/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m122s[0m 972ms/step - accuracy: 0.8096 - loss: 0.5862 - val_accuracy: 0.8220 - val_loss: 0.5666 - learning_rate: 0.0010
    Epoch 6/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m124s[0m 988ms/step - accuracy: 0.8180 - loss: 0.5663 - val_accuracy: 0.7574 - val_loss: 0.6947 - learning_rate: 0.0010
    Epoch 7/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m123s[0m 981ms/step - accuracy: 0.8146 - loss: 0.5593 - val_accuracy: 0.8231 - val_loss: 0.5184 - learning_rate: 0.0010
    Epoch 8/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m121s[0m 969ms/step - accuracy: 0.8280 - loss: 0.5311 - val_accuracy: 0.8084 - val_loss: 0.5994 - learning_rate: 0.0010
    Epoch 9/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m123s[0m 983ms/step - accuracy: 0.8299 - loss: 0.5057 - val_accuracy: 0.8299 - val_loss: 0.4765 - learning_rate: 0.0010
    Epoch 10/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m122s[0m 977ms/step - accuracy: 0.8379 - loss: 0.4992 - val_accuracy: 0.7834 - val_loss: 0.6284 - learning_rate: 0.0010
    Epoch 11/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m120s[0m 967ms/step - accuracy: 0.8312 - loss: 0.5086 - val_accuracy: 0.8039 - val_loss: 0.5945 - learning_rate: 0.0010
    Epoch 12/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 1s/step - accuracy: 0.8427 - loss: 0.4716
    Epoch 12: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m141s[0m 1s/step - accuracy: 0.8400 - loss: 0.4821 - val_accuracy: 0.8027 - val_loss: 0.6070 - learning_rate: 0.0010
    Epoch 13/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m146s[0m 1s/step - accuracy: 0.8545 - loss: 0.4342 - val_accuracy: 0.8220 - val_loss: 0.5146 - learning_rate: 5.0000e-04
    Epoch 14/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m145s[0m 1s/step - accuracy: 0.8616 - loss: 0.4157 - val_accuracy: 0.8356 - val_loss: 0.5083 - learning_rate: 5.0000e-04
    Epoch 15/30
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 1s/step - accuracy: 0.8656 - loss: 0.4012
    Epoch 15: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m125/125[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m145s[0m 1s/step - accuracy: 0.8652 - loss: 0.3997 - val_accuracy: 0.8333 - val_loss: 0.5316 - learning_rate: 5.0000e-04
    Time: 1784s  |  Epochs run: 15/30
    
    All models trained and saved.


## Loss and Accuracy Curves


```python
for name, hist in histories.items():
    epochs = range(1, len(hist['accuracy']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, hist['accuracy'],     label='Train',      marker='o', markersize=3)
    ax1.plot(epochs, hist['val_accuracy'], label='Validation', marker='s', markersize=3)
    ax1.set_title(f'{name} - Accuracy')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy'); ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, hist['loss'],     label='Train',      marker='o', markersize=3)
    ax2.plot(epochs, hist['val_loss'], label='Validation', marker='s', markersize=3)
    ax2.set_title(f'{name} - Loss')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss'); ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(name, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()
```


    
![png](LanguageTasks_files/LanguageTasks_39_0.png)
    



    
![png](LanguageTasks_files/LanguageTasks_39_1.png)
    



    
![png](LanguageTasks_files/LanguageTasks_39_2.png)
    


## Model Comparison


```python
plt.figure(figsize=(10, 5))
for name, hist in histories.items():
    plt.plot(hist['val_accuracy'], label=name, marker='o', markersize=3)
plt.title('Validation Accuracy - All Models')
plt.xlabel('Epoch')
plt.ylabel('Validation Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
for name, hist in histories.items():
    plt.plot(hist['val_loss'], label=name, marker='o', markersize=3)
plt.title('Validation Loss - All Models')
plt.xlabel('Epoch')
plt.ylabel('Validation Loss')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"\n{'Model':<20} {'Best Val Acc':>13} {'Best Val Loss':>14} {'Epochs':>8}")
print('-' * 57)
for name, hist in histories.items():
    print(
        f"{name:<20}"
        f" {max(hist['val_accuracy']):>12.2%}"
        f" {min(hist['val_loss']):>14.4f}"
        f" {len(hist['loss']):>8}"
    )
```


    
![png](LanguageTasks_files/LanguageTasks_41_0.png)
    



    
![png](LanguageTasks_files/LanguageTasks_41_1.png)
    


    
    Model                 Best Val Acc  Best Val Loss   Epochs
    ---------------------------------------------------------
    Simple RNN                 79.25%         0.8960       12
    LSTM                       83.22%         0.5332        9
    LSTM + Word2Vec            83.56%         0.4765       15


## Test Set Evaluation


```python
eval_models = {
    'Simple RNN':      rnn_model,
    'LSTM':            lstm_model,
    'LSTM + Word2Vec': lstm_w2v_model,
}

for name, model in eval_models.items():
    y_pred = np.argmax(model.predict(X_test_pad, verbose=0), axis=1)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'='*60}")
    print(f'  {name}')
    print(f"{'='*60}")
    print(f'  Test Accuracy: {acc:.4f} ({acc:.2%})')
    print()
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title(f'{name} - Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
```

    I0000 00:00:1778317585.860835   24235 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778317586.248638   34766 subprocess_compilation.cc:348] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_MatMul_1_25', 12 bytes spill stores, 12 bytes spill loads
    
    I0000 00:00:1778317591.606553   24242 dot_search_space.cc:240] All configs were filtered out because none of them sufficiently match the hints. Maybe the hints set does not contain a good representative set of valid configs? Working around this by using the full hints set instead.
    I0000 00:00:1778317591.989241   34843 subprocess_compilation.cc:348] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_MatMul_1_21', 12 bytes spill stores, 12 bytes spill loads
    


    
    ============================================================
      Simple RNN
    ============================================================
      Test Accuracy: 0.7800 (78.00%)
    
                    precision    recall  f1-score   support
    
    CULTURE & ARTS       0.65      0.66      0.65       215
         EDUCATION       0.73      0.62      0.67       203
             MONEY       0.73      0.64      0.68       351
            SPORTS       0.90      0.90      0.90      1015
              TECH       0.64      0.76      0.69       421
    
          accuracy                           0.78      2205
         macro avg       0.73      0.71      0.72      2205
      weighted avg       0.78      0.78      0.78      2205
    



    
![png](LanguageTasks_files/LanguageTasks_43_2.png)
    


    
    ============================================================
      LSTM
    ============================================================
      Test Accuracy: 0.8104 (81.04%)
    
                    precision    recall  f1-score   support
    
    CULTURE & ARTS       0.71      0.71      0.71       215
         EDUCATION       0.71      0.70      0.71       203
             MONEY       0.68      0.79      0.73       351
            SPORTS       0.97      0.85      0.90      1015
              TECH       0.72      0.84      0.78       421
    
          accuracy                           0.81      2205
         macro avg       0.76      0.78      0.77      2205
      weighted avg       0.83      0.81      0.81      2205
    



    
![png](LanguageTasks_files/LanguageTasks_43_4.png)
    


    
    ============================================================
      LSTM + Word2Vec
    ============================================================
      Test Accuracy: 0.8308 (83.08%)
    
                    precision    recall  f1-score   support
    
    CULTURE & ARTS       0.63      0.82      0.71       215
         EDUCATION       0.69      0.69      0.69       203
             MONEY       0.83      0.73      0.78       351
            SPORTS       0.93      0.90      0.92      1015
              TECH       0.79      0.82      0.80       421
    
          accuracy                           0.83      2205
         macro avg       0.78      0.79      0.78      2205
      weighted avg       0.84      0.83      0.83      2205
    



    
![png](LanguageTasks_files/LanguageTasks_43_6.png)
    


# Part 4 - Error Analysis

## Misclassified Examples


```python
best_model      = lstm_w2v_model
best_model_name = 'LSTM + Word2Vec'

y_pred_best = np.argmax(best_model.predict(X_test_pad, verbose=0), axis=1)
misclassified_idx = np.where(y_pred_best != y_test)[0]

print(f'Model           : {best_model_name}')
print(f'Total samples   : {len(y_test):,}')
print(f'Misclassified   : {len(misclassified_idx):,}')
print(f'Accuracy        : {1 - len(misclassified_idx)/len(y_test):.2%}')
print()
print('Sample Misclassified Headlines:')
print('=' * 70)

for rank, i in enumerate(misclassified_idx[:3], 1):
    print(f'\nExample {rank}:')
    print(f'  Original  : {X_test[i]}')
    print(f'  True label: {class_names[y_test[i]]}')
    print(f'  Predicted : {class_names[y_pred_best[i]]}')
    print('-' * 70)
```

    Model           : LSTM + Word2Vec
    Total samples   : 2,205
    Misclassified   : 373
    Accuracy        : 83.08%
    
    Sample Misclassified Headlines:
    ======================================================================
    
    Example 1:
      Original  : game boy childhood dream finally exists
      True label: TECH
      Predicted : CULTURE & ARTS
    ----------------------------------------------------------------------
    
    Example 2:
      Original  : judicial negligence compound political negligence south carolina
      True label: EDUCATION
      Predicted : CULTURE & ARTS
    ----------------------------------------------------------------------
    
    Example 3:
      Original  : tale autism spectrum friend amberdawn
      True label: CULTURE & ARTS
      Predicted : EDUCATION
    ----------------------------------------------------------------------


## Model Complexity vs Performance


```python
complexity_data = []
for name, model in eval_models.items():
    total_params = model.count_params()
    y_pred = np.argmax(model.predict(X_test_pad, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    complexity_data.append({
        'Model': name,
        'Parameters': total_params,
        'Test Accuracy': round(acc, 4),
        'Best Val Accuracy': round(max(histories[name]['val_accuracy']), 4),
        'Epochs Trained': len(histories[name]['loss'])
    })

complexity_df = pd.DataFrame(complexity_data)
print(complexity_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(complexity_df))
width = 0.35
bars1 = ax.bar(x - width/2, complexity_df['Test Accuracy'],     width, label='Test Accuracy',     color='steelblue')
bars2 = ax.bar(x + width/2, complexity_df['Best Val Accuracy'], width, label='Best Val Accuracy', color='orange')
ax.set_xticks(x)
ax.set_xticklabels(complexity_df['Model'])
ax.set_ylabel('Accuracy')
ax.set_title('Model Complexity vs Performance')
ax.legend()
ax.set_ylim(0, 1)
for bar in list(bars1) + list(bars2):
    ax.annotate(
        f'{bar.get_height():.2%}',
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, 3), textcoords='offset points', ha='center', fontsize=9
    )
plt.tight_layout()
plt.show()
```

              Model  Parameters  Test Accuracy  Best Val Accuracy  Epochs Trained
         Simple RNN     1334725         0.7800             0.7925              12
               LSTM     1725189         0.8104             0.8322               9
    LSTM + Word2Vec     1725189         0.8308             0.8356              15



    
![png](LanguageTasks_files/LanguageTasks_48_1.png)
    


## Why the model gets it wrong

**Common error patterns:**

1. **Overlapping words** - words like 'game', 'win', 'show' appear in multiple categories so the model gets confused

2. **Headlines are short** - after removing stopwords, some headlines are only 2-3 tokens which isn't much signal to work with

3. **Ambiguous words** - common words like 'new', 'report', 'star' appear across all categories and don't help narrow it down

**Improvements already applied in this notebook:**

| Change | Why it helped |
|---|---|
| Bidirectional stacked LSTM | reads headline both left-to-right and right-to-left |
| Embedding dim 64 -> 128 | richer word vectors |
| recurrent_dropout on LSTM | reduces overfitting |
| BatchNormalization | smoother training |
| Balanced class weights | stops the model from just predicting the majority class |
| Word2Vec skip-gram, window=7, 30 epochs | better embeddings for short headlines |

**Still worth trying:**

| Idea | Expected gain |
|---|---|
| GloVe 300d or Google News Word2Vec | better pretrained vectors than in-corpus W2V |
| Fine-tune DistilBERT | should push accuracy above 90% |
| Data augmentation (synonym swap) | helps underrepresented classes |
| Skip lemmatizer for proper nouns | currently corrupts names (e.g. Wills -> will) |

# Part 5 - Gradio GUI

simple interface to test the models on any headline you want


```python
import gradio as gr


def predict_headline(headline: str, model_choice: str) -> tuple:
    model_map = {
        'Simple RNN':      rnn_model,
        'LSTM':            lstm_model,
        'LSTM + Word2Vec': lstm_w2v_model,
    }
    if not headline.strip():
        return 'Please enter a headline.', {}

    model   = model_map[model_choice]
    cleaned = clean_text(headline)
    seq     = tokenizer.texts_to_sequences([cleaned])
    padded  = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')

    probs   = model.predict(padded, verbose=0)[0]
    top_idx = int(np.argmax(probs))

    label_text      = f'**{class_names[top_idx]}** ({probs[top_idx]:.1%} confidence)'
    confidence_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    return label_text, confidence_dict


iface = gr.Interface(
    fn=predict_headline,
    inputs=[
        gr.Textbox(
            label='News Headline',
            placeholder='e.g. Scientists discover new planet outside our solar system',
            lines=2
        ),
        gr.Dropdown(
            choices=['Simple RNN', 'LSTM', 'LSTM + Word2Vec'],
            label='Select Model',
            value='LSTM + Word2Vec'
        )
    ],
    outputs=[
        gr.Markdown(label='Prediction'),
        gr.Label(label='Confidence Scores', num_top_classes=num_classes)
    ],
    title='News Category Classifier',
    description='Enter any news headline to classify it using RNN or LSTM models trained on the news category dataset.',
    examples=[
        ['Scientists discover a new species of dinosaur in Argentina',  'LSTM + Word2Vec'],
        ['Apple unveils new iPhone with AI-powered camera',             'LSTM + Word2Vec'],
        ['Lakers win the NBA championship after overtime thriller',     'LSTM + Word2Vec'],
        ['School introduces AI tutoring tools for students',           'LSTM + Word2Vec'],
    ]
)

iface.launch(share=False, inline=True)
```


    ---------------------------------------------------------------------------

    NameError                                 Traceback (most recent call last)

    Cell In[1], line 42
         38         )
         39     ],
         40     outputs=[
         41         gr.Markdown(label='Prediction'),
    ---> 42         gr.Label(label='Confidence Scores', num_top_classes=num_classes)
         43     ],
         44     title='News Category Classifier',
         45     description='Enter any news headline to classify it using RNN or LSTM models trained on the news category dataset.',


    NameError: name 'num_classes' is not defined



```python

```
