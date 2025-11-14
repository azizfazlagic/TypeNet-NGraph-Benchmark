import math
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers
from keras.models import Sequential
from keras.layers import Dropout, LSTM, BatchNormalization, Masking, Input
from preprocessing import FEATURE_COLS

INPUT_DIR = "preprocessed_data"
METADATA_FILE = f"{INPUT_DIR}/participant_sections_metadata.feather"

ENROLLMENT_SEQUENCES_PER_SUBJECT = 15
KEYSTROKES_PER_SEQ = 50
FEATURES_PER_KEYSTROKE = len(FEATURE_COLS)
INPUT_SHAPE = (KEYSTROKES_PER_SEQ, FEATURES_PER_KEYSTROKE)
BATCH_SIZE = 512
SEED = 58
MARGIN = 1.5
LEARNING_RATE = 0.01
EPOCHS = 50

TRAIN_RATIO = 0.40
VAL_RATIO = 0.006

keras.utils.set_random_seed(SEED)

def load_metadata(metadata_path: str) -> pd.DataFrame:
    df = pd.read_feather(metadata_path).dropna()
    df["participant_id"] = df["participant_id"].astype(int)
    return df.set_index("participant_id")


def parse_sections_column(df: pd.DataFrame) -> pd.Series:
    return df["sections"].apply(lambda s: np.array(s, dtype=int))


def zero_pad_rows(df: pd.DataFrame, target_length: int) -> pd.DataFrame:
    n_to_append = target_length - df.shape[0]
    if n_to_append > 0:
        padding = pd.DataFrame(np.zeros((n_to_append, df.shape[1])), columns=df.columns)
        return pd.concat([df, padding])
    else:
        return df.head(target_length)


def load_data_splits():
    participants_sections = load_metadata(METADATA_FILE)
    parsed_sections = parse_sections_column(participants_sections)
    
    participants = np.array(parsed_sections.index.sort_values())
    n_total = len(participants)

    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    train_ids = participants[:n_train]
    val_ids = participants[n_train:n_train + n_val]
    test_ids = participants[n_train + n_val:]

    return train_ids, val_ids, test_ids, parsed_sections


class TripletIdSequence(keras.utils.Sequence):
    def __init__(self, participant_ids, enrollment_sequences, parsed_sections, **kwargs):
        super().__init__(**kwargs)
        self.participant_ids = participant_ids
        self.enrollment_sequences = enrollment_sequences
        self.parsed_sections = parsed_sections
        self.mapping = np.repeat(np.arange(len(self.participant_ids)), self.enrollment_sequences)

    def __len__(self):
        return math.ceil(len(self.participant_ids) * self.enrollment_sequences)

    def __getitem__(self, index):
        anchor_id = self.participant_ids[self.mapping[index]]
        anchor_sections = self.parsed_sections.loc[anchor_id]
        anchor_section = anchor_sections[index % self.enrollment_sequences]

        positive_id = anchor_id
        positive_sections = self.parsed_sections.loc[positive_id]
        positive_sections = positive_sections[positive_sections != anchor_section]
        if len(positive_sections) == 0:
            positive_sections = self.parsed_sections.loc[positive_id]
        positive_section = np.random.choice(positive_sections)

        negative_id = np.random.choice(self.participant_ids)
        while negative_id == anchor_id:
            negative_id = np.random.choice(self.participant_ids)
        negative_section = np.random.choice(self.parsed_sections.loc[negative_id])

        return (anchor_id, anchor_section), (positive_id, positive_section), (negative_id, negative_section)


class KeystrokeTripletSequence(keras.utils.Sequence):
    def __init__(self, batch_size, participant_ids, parsed_sections, **kwargs):
        super().__init__(**kwargs)
        self.batch_size = batch_size
        self.participant_ids = participant_ids
        self.parsed_sections = parsed_sections
        self.indices = TripletIdSequence(participant_ids, ENROLLMENT_SEQUENCES_PER_SUBJECT, parsed_sections)

    def __len__(self):
        return math.ceil(len(self.participant_ids) * ENROLLMENT_SEQUENCES_PER_SUBJECT / self.batch_size)

    def __getitem__(self, generator_idx):
        anchor_batch = np.empty((self.batch_size, *INPUT_SHAPE))
        positive_batch = np.empty((self.batch_size, *INPUT_SHAPE))
        negative_batch = np.empty((self.batch_size, *INPUT_SHAPE))

        for i in range(self.batch_size):
            (anchor_id, anchor_section_id), (pos_id, pos_section_id), (neg_id, neg_section_id) = self.indices[generator_idx]

            anchor_df = pd.read_feather(f"{INPUT_DIR}/{anchor_id}/{anchor_id}_section_{anchor_section_id}_keystrokes.feather", columns=FEATURE_COLS)
            positive_df = pd.read_feather(f"{INPUT_DIR}/{pos_id}/{pos_id}_section_{pos_section_id}_keystrokes.feather", columns=FEATURE_COLS)
            negative_df = pd.read_feather(f"{INPUT_DIR}/{neg_id}/{neg_id}_section_{neg_section_id}_keystrokes.feather", columns=FEATURE_COLS)

            anchor_batch[i] = zero_pad_rows(anchor_df, KEYSTROKES_PER_SEQ).values
            positive_batch[i] = zero_pad_rows(positive_df, KEYSTROKES_PER_SEQ).values
            negative_batch[i] = zero_pad_rows(negative_df, KEYSTROKES_PER_SEQ).values

        return (anchor_batch, positive_batch, negative_batch), np.zeros((self.batch_size, 1), dtype=np.float32)


def build_embedding() -> keras.Model:
    model = Sequential(name="embedding_rnn")
    model.add(Input(shape=INPUT_SHAPE))
    model.add(Masking(mask_value=0.0))
    model.add(BatchNormalization())
    model.add(LSTM(128, return_sequences=True, recurrent_dropout=0.2))
    model.add(Dropout(0.5))
    model.add(BatchNormalization())
    model.add(LSTM(128, recurrent_dropout=0.2))
    model.add(Dropout(0.5))
    return model

# Distance layer code from:
# https://keras.io/examples/vision/siamese_network/

class DistanceLayer(layers.Layer):
    def call(self, anchor, positive, negative):
        ap_distance = tf.reduce_sum(tf.square(anchor - positive), axis=-1)
        an_distance = tf.reduce_sum(tf.square(anchor - negative), axis=-1)
        return ap_distance, an_distance
    
# Siamese code from:
# https://keras.io/examples/vision/siamese_network/

class TypeNet(keras.Model):
    def __init__(self, siamese_network, margin=MARGIN):
        super().__init__()
        self.siamese_network = siamese_network
        self.margin = margin
        self.loss_tracker = keras.metrics.Mean(name="loss")

    def call(self, inputs):
        return self.siamese_network(inputs)

    def _compute_loss(self, x):
        ap_distance, an_distance = self.siamese_network(x)
        loss = ap_distance - an_distance + self.margin
        return tf.maximum(loss, 0.0)

    def train_step(self, data):
        x, _ = data
        with tf.GradientTape() as tape:
            loss = self._compute_loss(x)
        grads = tape.gradient(loss, self.siamese_network.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.siamese_network.trainable_weights))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    def test_step(self, data):
        x, _ = data
        loss = self._compute_loss(x)
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    @property
    def metrics(self):
        return [self.loss_tracker]


embedding = build_embedding()
anchor_input = layers.Input(name="anchor", shape=INPUT_SHAPE)
positive_input = layers.Input(name="positive", shape=INPUT_SHAPE)
negative_input = layers.Input(name="negative", shape=INPUT_SHAPE)

distances = DistanceLayer()(
    embedding(anchor_input),
    embedding(positive_input),
    embedding(negative_input),
)

siamese_network = keras.Model(
    inputs=[anchor_input, positive_input, negative_input],
    outputs=distances,
    name="siamese_network"
)

siamese_model = TypeNet(siamese_network, margin=MARGIN)

siamese_model.build([
    (None, *INPUT_SHAPE),
    (None, *INPUT_SHAPE),
    (None, *INPUT_SHAPE)
])

siamese_model.summary()

def main():
    train_ids, val_ids, test_ids, parsed_sections = load_data_splits()
    
    train_dataset = KeystrokeTripletSequence(BATCH_SIZE, train_ids, parsed_sections)
    val_dataset = KeystrokeTripletSequence(BATCH_SIZE, val_ids, parsed_sections)

    optim = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    siamese_model.compile(optimizer=optim)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            "checkpoint-{epoch:02d}-{loss:.3f}-{val_loss:.3f}.keras",
            monitor="val_loss",
            save_best_only=False,
        ),
        keras.callbacks.TensorBoard(log_dir="./logs-tensorboard"),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.ReduceLROnPlateau(
            monitor="loss", factor=0.5, patience=2, min_lr=1e-4, verbose=1
        ),
    ]

    siamese_model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        shuffle=True,
    )

if __name__ == "__main__":
    main()