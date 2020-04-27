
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

# Part 2 Increment: Audio feature extraction and comparing all the accents.

1.In this project we are using CNN approach to solve problem set. (CNN) have been used for spectrographic analysis of sound data for music classification (Costa,Oliveira, and Silla 2017) and for recognizing aspects of human speech.

2.The other available approach is KNN,GMN however those approached doesn't give satisfactory results. K-Nearest Neighbour (KNN) is a supervised learning technique where a new instance is classified based on the closest training samples present in the feature space. The proposed KNN model classifies the given input signal is either speech or music. Keywords: Speech, Music, Feature Extraction, KNN.

3.A convolutional neural network (CNN) based architecture which captures a hierarchy of features to beat the previous benchmarks of accent classification, through a novel and elegant technique of applying variable filter sizes along the frequency band of the audio utterances.
However, it is found that these simple features-based methods cannot offer satisfactory results particularly when a smaller window is used or when more audio classes such as environment sounds are taken into consideration.

4.
![](https://github.com/tejaswini99-star/Python-Project/blob/master/c1.JPG)

 ![](https://github.com/tejaswini99-star/Python-Project/blob/master/o1.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/c2.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/c21.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/c22.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/o2.JPG)
### Audio wave

Different sampling rates are plotted, at 44kHz, 6kHz and 1000kHz and see how they differ, using the female version of the audio.We have used female french voice.

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f1.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f12.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f13.JPG)

We analyzed male voice at 44kHz, 6kHz and 1000kHz.

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f2.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f21.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f22.JPG)

We have observed that a male speaker seems to have a more consistent pitch overtime versus the female counter part, whom we can clearly see an obvious huge spike in amplitude.
### MFCC
On the feature we have worked on the MFCC which is a represetation of the vocal tract that produces the sound.

 MFCC for female version
![](https://github.com/tejaswini99-star/Python-Project/blob/master/f3.JPG)

 MFCC for male version
![](https://github.com/tejaswini99-star/Python-Project/blob/master/f31.JPG)

### Log Mel-Spectogram

A time by frequency representation of the audio wave form is called a spectogram. That spectogram is then mapped to the Mel-scales thus giving us the Mel-spectogram. We prefer log as human perception of sound intensity is log in nature.

Log Mel-spectogram for Female

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f32.JPG)

Log Mel-spectogram for Male

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f32%20o.JPG)

We have observed that the female version reaches a higher frequency compared to the male counterpart.

### Harmonic-percussive source separation

This feature seperates the harmonic and the percussive source of an audio file.
![](https://github.com/tejaswini99-star/Python-Project/blob/master/f33.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/f33%20oJPG)

### KNN

The sample code that we have worked on knn.

![](https://github.com/tejaswini99-star/Python-Project/blob/master/1.JPG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/2.JPG)

6.We used Google colab to run code and we have uploaded recordings file to google drive and accessed through google colab.




The dataset has been taken from –

https://www.kaggle.com/rtatman/speech-accent-archive

### Code:
![](https://github.com/tejaswini99-star/Python-Project/blob/master/input1.PNG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/output1.PNG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/input2.PNG)

![](https://github.com/tejaswini99-star/Python-Project/blob/master/output2.PNG)


Contributions:
Srujan - code(worked on cnn and MFCC)
Alekhya - code(worked on cnn, Audio wave)
Tejaswini - code(worked on knn, Log Mel-spectogram and wiki)
Sai SivaReddy -code(worked on knn, Harmonic-percussive source separation and wiki)