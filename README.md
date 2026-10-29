# Draw & Guess - Deep Learning Mini Project

A web game where you draw a doodle and a CNN (trained on Google's Quick Draw dataset) guesses what it is in real time.

## Folder structure

```
draw-and-guess/
├── app.py              # Flask backend with /predict endpoint
├── model.h5            # trained model (from train_colab.py)  <-- copy here
├── labels.json         # class names (from train_colab.py)     <-- copy here
├── requirements.txt
└── templates/
    └── index.html      # drawing canvas + game UI
```

## How to run

1. Copy `model.h5` and `labels.json` (downloaded from Colab) into this folder.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Start the server:
   ```
   python app.py
   ```
4. Open http://127.0.0.1:5000 in your browser, click **Start Game**, and draw.

## Game features

- 5 rounds per game with a 3-2-1-GO countdown and a timer bar (Easy 30s / Normal 20s / Hard 12s)
- Pause / Resume, Skip, Clear and End Game (shortcuts: P = pause, C = clear)
- A missed round ends the game; skipped rounds continue to the next round
- Game-over screen with final score, rank, and thumbnails of every drawing (green = AI guessed it)
- Score = 100 + time bonus + streak bonus; high score saved in the browser
- Sound effects (generated in the browser, mute button in the header) and confetti / shake / pop animations
- The AI guesses live while you are still drawing

## How it works

1. The canvas captures the drawing and sends it to `/predict` every time you lift the pen.
2. The backend crops the drawing, pads it to a square and resizes it to 28x28 (same format as the Quick Draw training data).
3. The CNN outputs softmax probabilities for 10 classes and the top 3 guesses are shown.
4. If the AI guesses the target word with 50%+ confidence, you score points (faster = more points).

## Model

- Dataset: Google Quick Draw (10 classes, 5,000 images each)
- Architecture: Conv(32) - MaxPool - Conv(64) - MaxPool - Conv(128) - MaxPool - Dense(128) - Dropout(0.5) - Softmax(10)
- Loss: sparse categorical cross-entropy, Optimizer: Adam
- Regularization: Dropout and early stopping

## Syllabus mapping

- Unit 1: activation functions (ReLU, softmax), forward/back propagation, cost function, classification, overfitting and regularization, validation and testing
- Unit 2: convolution, filters, padding, pooling, weight sharing, LeNet-style CNN architecture, performance metrics, model deployment (Flask)
