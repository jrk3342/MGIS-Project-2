# Model Card

## Decision and user

Music teams and production companies. Whether to take on an artist's track and release it
  on Spotify.
## Unit of prediction
 One row per track or song.

## Target

Popularity: a song's Spotify popularity score, on a scale from 1 to 100.

## Data

- **Data type:** Real-world data.
- **Dataset size:** 114,000 rows before cleaning; 80,293 rows after cleaning.
- **Source:** Maharshi Pandya. (2022). *Spotify Tracks Dataset* [Dataset].
  Kaggle. <https://doi.org/10.34740/KAGGLE/DSV/4372070>

## Features

| Feature | Known at time of prediction |
|---|---|
| Duration (ms) | Yes |
| Explicit | Yes |
| Danceability | Yes |
| Key | Yes |
| Loudness | Yes |
| Mode | Yes |
| Speechiness | Yes |
| Acousticness | Yes |
| Instrumentalness | Yes |
| Liveness | Yes |
| Valence | Yes |
| Tempo | Yes |
| Time signature | Yes |
| Track genre | Yes |

**Excluded on purpose** 
- Unnamed - ID
- Track_id - ID 
- Artists - Not valuable to use case 
- Album_name - Not valuable to use case 
- Track_name - Not valuble to use case 

## Evaluation

- **Train/test split:** Random 70/30 split. The data does not have a time
  component.
- **Baseline:** The mean popularity socre, 37.15 for every song, MAE: 15.15, RSME: 18.17 
- **Model:** A random forest regressor using all features, MAE: 10.55 RSME: 13.94
- **Weakest segment:** The model is weaker for songs that would have a higher popularity score, with a mean popularity score of 37.15, the average track in the train data has a lower popularity meaning it has less of a referance for songs with a higher popularity score. 

## Do Not Use it for 

Do not use this for making descisions about artists beyond descisions related to Spotify. The data only includes information about songs released on spotify.

## Recommendation

The recomendation would change if the predicted proability is higher then the average. If a song has a predictied popularity of the mean or higher it should be relased on spotify. 
