import csv
import warnings
from pathlib import Path
from typing import NamedTuple, TypeAlias
import pandas as pd
import numpy as np
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

ParticipantId: TypeAlias = int
SectionId: TypeAlias = int
FeaturesDF: TypeAlias = pd.DataFrame

class ParticipantResult(NamedTuple):
    participant_id: ParticipantId
    success: bool
    sections: list[SectionId]

DATA_FOLDER = Path('keystroke_files')
OUTPUT_FOLDER = Path('preprocessed_data')
ENCODING = 'ISO-8859-15'
EXCLUDED_PARTICIPANTS: tuple[ParticipantId, ...] = (3, 127969)

TIMING_COLS = [
    'UD',
    'DU', 'UU', 'DD', 'PR',
    'DD2', 'UU2', 'PR2', 'RP2'
]
FEATURE_COLS = TIMING_COLS + ['KEYCODE']



def load_participants() -> np.ndarray:
    metadata_path = DATA_FOLDER / 'metadata_participants.txt'
    participants = pd.read_table(metadata_path)['PARTICIPANT_ID']
    return participants[~participants.isin(EXCLUDED_PARTICIPANTS)].to_numpy(copy=False)


def extract_features(df: pd.DataFrame) -> FeaturesDF:
    result = df.copy()

    press_next = result['PRESS_TIME'].shift(-1)
    release_next = result['RELEASE_TIME'].shift(-1)
    press_next2 = result['PRESS_TIME'].shift(-2)
    release_next2 = result['RELEASE_TIME'].shift(-2)
    press_next3 = result['PRESS_TIME'].shift(-3)
    release_next3 = result['RELEASE_TIME'].shift(-3)
    press_next4 = result['PRESS_TIME'].shift(-4)
    release_next4 = result['RELEASE_TIME'].shift(-4)

    result = result.assign(
        UD=result['RELEASE_TIME'] - result['PRESS_TIME'],
        
        DU=press_next - result['RELEASE_TIME'],
        UU=release_next - result['RELEASE_TIME'],
        DD=press_next - result['PRESS_TIME'],
        PR=release_next - result['PRESS_TIME'],
        
        DD2=press_next2 - result['PRESS_TIME'],
        UU2=release_next2 - result['RELEASE_TIME'],
        PR2=release_next2 - result['PRESS_TIME'],
        RP2=press_next2 - result['RELEASE_TIME'],
        
        DD3=press_next3 - result['PRESS_TIME'],
        UU3=release_next3 - result['RELEASE_TIME'],
        PR3=release_next3 - result['PRESS_TIME'],
        RP3=press_next3 - result['RELEASE_TIME'],
        
        DD4=press_next4 - result['PRESS_TIME'],
        UU4=release_next4 - result['RELEASE_TIME'],
        PR4=release_next4 - result['PRESS_TIME'],
        RP4=press_next4 - result['RELEASE_TIME']
    )

    result = result.dropna()

    result = result.drop(['PRESS_TIME', 'RELEASE_TIME', 'TEST_SECTION_ID'], axis=1)

    result[TIMING_COLS] /= 1000
    result['KEYCODE'] /= 255

    result[FEATURE_COLS] = result[FEATURE_COLS].clip(lower=0, upper=1)
    return result


def load_participant_data(participant_id: ParticipantId) -> pd.DataFrame | None:
    """Load keystroke data for a single participant, if available."""
    file_path = DATA_FOLDER / f'{participant_id}_keystrokes.txt'
    try:
        return pd.read_table(
            file_path,
            encoding=ENCODING,
            quoting=csv.QUOTE_NONE,
            usecols=['TEST_SECTION_ID', 'KEYCODE', 'PRESS_TIME', 'RELEASE_TIME'],
            on_bad_lines='skip'
        )
    except Exception as e:
        print(f"Error loading data for participant {participant_id}: {e}")
        return None


def save_section_features(features: FeaturesDF, participant_id: ParticipantId, section_id: SectionId):
    out_dir = OUTPUT_FOLDER / str(participant_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{participant_id}_section_{section_id}_keystrokes.feather'
    features.reset_index(drop=True).to_feather(out_path)


def process_participant(participant_id: ParticipantId) -> ParticipantResult:
    participant_data = load_participant_data(participant_id)
    if participant_data is None:
        return ParticipantResult(participant_id, False, [])

    section_ids = []
    try:
        for section_id, section_data in participant_data.groupby('TEST_SECTION_ID'):
            features = extract_features(section_data)
            save_section_features(features, participant_id, section_id)
            section_ids.append(section_id)
        return ParticipantResult(participant_id, True, section_ids)
    except Exception as e:
        print(f"Error processing participant {participant_id}: {e}")
        return ParticipantResult(participant_id, False, [])


def create_metadata_file(participant_results: list[ParticipantResult]) -> Path | None:
    metadata_path = OUTPUT_FOLDER / 'participant_sections_metadata.feather'
    metadata_rows = [
        {'participant_id': pid, 'sections': sorted(secs)}
        for pid, success, secs in participant_results if success and secs
    ]
    if metadata_rows:
        pd.DataFrame(metadata_rows).to_feather(metadata_path)
        return metadata_path
    return None


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    
    participants = load_participants()

    results = Parallel(n_jobs=-1, verbose=10)(
        delayed(process_participant)(pid) for pid in participants
    )

    create_metadata_file(results)

if __name__ == "__main__":
    main()