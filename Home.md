
# Python Project Proposal

## Speech Accent Archive Data set



### Team Members:

Alekhya Thangallapelly (12567125) (Class ID: 1) 
Tejaswini Rayapati (16292187) (Class ID: 23) 
Srujan Reddy Tirupally (16291102) (Class ID:21) 
Saishivareddy Vootukuru(16292488)(Class ID:16) 

### Inspiration:

Inspiration for the following data set had been originated from the below mentioned reasons. Anyone who finds foreign accent to be interesting. Linguists who do research on different accents. Engineers who train speech recognition machines. ESL teachers who instruct non-native speakers of English.


### Approach:
• Converted wav audio files into Mel Frequency Cepstral Coefficients graph.
• The MFCC was fed into a 2-Dimensional Convolutional Neural Network (CNN) to predict the native language class.
•	├── src
├── accuracy.py ├── fromwebsite.py ├── getaudio.py ├── getsplit.py ├── trainmodel.py ├── models
├── cnn_model138.h5 ├── logs
├── events.out.tfevents.1506987325.ip-172-31-47-225 └── audio. As we are using audio files, it includes more data for speed and flexibility we are using cnn model.


### Dependencies:
•	Python 3.5 (https://www.python.org/download/releases/2.7/)
o	Keras (https://keras.io/)
•	Numpy (http://www.numpy.org/)
•	BeautifulSoup (https://www.crummy.com/software/BeautifulSoup/)
•	Pydub (https://github.com/jiaaro/pydub)
•	Sklearn (http://scikit-learn.org/stable/)
•	Librosa (http://librosa.github.io/librosa/)




### Project Description:
Every individual has their own dialects or mannerisms in which they speak. This project revolves around the detection of backgrounds of every individual using their speeches. The goal in this project is to classify various types of accents, specifically foreign accents, by the native language of the speaker. This project allows to detect the demographic and linguistic backgrounds of the speakers by comparing different speech outputs with the speech accent archive dataset in order to determine which variables are key predictors of each accent. The speech accent archive demonstrates that accents are systematic rather than merely mistaken speech. Given a recording of a speaker speaking a known script of English words, this project predicts the speaker’s native language.



### Dataset:

This dataset contains 2140 speech samples, each from a different talker reading the same reading passage. Talkers come from 177 countries and have 214 different native languages. Each talker is speaking in English.

In this project below mentioned analysis will be performed.

•	Audio Sampling at various frequencies
•	MFCC (Mel-Frequency Cepstral Coefficient)
•	Log Mel-Spectrogram
•	Harmonic-percussive source separation
•	Chroma


### Data set Description:

This data set contains the following files:
 
•	reading-passage.txt: the text all speakers read
•	speakers_all.csv: demographic information on every speaker
•	recording: a zipped folder containing .mp3 files with speech

Part 2 Increment: Audio feature extraction and comparing all the accents.


The dataset has been taken from –

https://www.kaggle.com/rtatman/speech-accent-archive

### Code:
![](https://github.com/tejaswini99-star/Python-Project/blob/master/input1.PNG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/output1.PNG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/input2.PNG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/output2.PNG)


Contributions:
Srujan - 75% of code
Alekya - Project Proposal
Tejaswini - Wiki 
Sai SivaReddy - 25% of code and helped in wiki