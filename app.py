import pickle
import streamlit as st
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import sys
import time
from spotipy.exceptions import SpotifyException
import json
from sklearn.feature_extraction.text import TfidfVectorizer

# Error handling for imports
try:
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    st.error("Please install scikit-learn using: pip install scikit-learn")
    sys.exit(1)

CLIENT_ID = "a6bcdf7547534366af15b1632b55d9db"
CLIENT_SECRET = "601be37a610047aaa8e6f010395514da"

# Cache for audio features
AUDIO_FEATURES_CACHE = {}
CACHE_FILE = 'audio_features_cache.json'

def load_cache():
    global AUDIO_FEATURES_CACHE
    try:
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, 'r') as f:
                AUDIO_FEATURES_CACHE = json.load(f)
    except Exception as e:
        st.warning(f"Could not load cache: {str(e)}")

def save_cache():
    try:
        with open(CACHE_FILE, 'w') as f:
            json.dump(AUDIO_FEATURES_CACHE, f)
    except Exception as e:
        st.warning(f"Could not save cache: {str(e)}")

# Load cache at startup
load_cache()

# Initialize the Spotify client with retry logic
def initialize_spotify_client():
    max_retries = 3
    retry_delay = 2  # seconds
    
    for attempt in range(max_retries):
        try:
            client_credentials_manager = SpotifyClientCredentials(
                client_id=CLIENT_ID,
                client_secret=CLIENT_SECRET
            )
            sp = spotipy.Spotify(client_credentials_manager=client_credentials_manager)
            return sp
        except Exception as e:
            if attempt == max_retries - 1:
                st.error(f"Failed to initialize Spotify client after {max_retries} attempts: {str(e)}")
                sys.exit(1)
            time.sleep(retry_delay)
            retry_delay *= 2  # Exponential backoff

sp = initialize_spotify_client()

def get_song_album_cover_url(song_name, artist_name):
    max_retries = 3
    retry_delay = 2
    
    for attempt in range(max_retries):
        try:
            search_query = f"track:{song_name} artist:{artist_name}"
            results = sp.search(q=search_query, type="track")

            if results and results["tracks"]["items"]:
                track = results["tracks"]["items"][0]
                album_cover_url = track["album"]["images"][0]["url"]
                return album_cover_url
            else:
                return "https://i.postimg.cc/0QNxYz4V/social.png"
        except SpotifyException as e:
            if e.http_status == 429:  # Rate limit exceeded
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    retry_delay *= 2
                    continue
            st.warning(f"Could not fetch album cover for {song_name}: {str(e)}")
            return "https://i.postimg.cc/0QNxYz4V/social.png"
        except Exception as e:
            st.warning(f"Could not fetch album cover for {song_name}: {str(e)}")
            return "https://i.postimg.cc/0QNxYz4V/social.png"

def get_audio_features(song_name, artist_name):
    # Check cache first
    cache_key = f"{song_name}_{artist_name}"
    if cache_key in AUDIO_FEATURES_CACHE:
        return AUDIO_FEATURES_CACHE[cache_key]

    max_retries = 3
    retry_delay = 2
    
    for attempt in range(max_retries):
        try:
            search_query = f"track:{song_name} artist:{artist_name}"
            results = sp.search(q=search_query, type="track")
            
            if results and results["tracks"]["items"]:
                track_id = results["tracks"]["items"][0]["id"]
                features = sp.audio_features(track_id)
                if features and features[0]:
                    # Cache the result
                    AUDIO_FEATURES_CACHE[cache_key] = features[0]
                    save_cache()
                    return features[0]
            return None
        except SpotifyException as e:
            if e.http_status == 429:  # Rate limit exceeded
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    retry_delay *= 2
                    continue
            st.warning(f"Could not fetch audio features for {song_name}: {str(e)}")
            return None
        except Exception as e:
            st.warning(f"Could not fetch audio features for {song_name}: {str(e)}")
            return None

def content_based_recommend(song):
    try:
        index = music[music['song'] == song].index[0]
        distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
        recommended_music_names = []
        recommended_music_posters = []
        for i in distances[1:5]:
            artist = music.iloc[i[0]].artist
            recommended_music_posters.append(get_song_album_cover_url(music.iloc[i[0]].song, artist))
            recommended_music_names.append(music.iloc[i[0]].song)
        return recommended_music_names, recommended_music_posters
    except Exception as e:
        st.error(f"Error in content-based recommendation: {str(e)}")
        return [], []

def text_based_recommend(song):
    try:
        # Create a TF-IDF vectorizer
        tfidf = TfidfVectorizer(stop_words='english')
        
        # Fit and transform the text data
        tfidf_matrix = tfidf.fit_transform(music['text'])
        
        # Get the index of the selected song
        index = music[music['song'] == song].index[0]
        
        # Calculate cosine similarity
        cosine_sim = cosine_similarity(tfidf_matrix[index], tfidf_matrix).flatten()
        
        # Get the top 5 most similar songs
        similar_indices = cosine_sim.argsort()[-6:-1][::-1]  # Exclude the song itself
        
        recommended_music_names = []
        recommended_music_posters = []
        
        for i in similar_indices:
            artist = music.iloc[i]['artist']
            recommended_music_posters.append(get_song_album_cover_url(music.iloc[i]['song'], artist))
            recommended_music_names.append(music.iloc[i]['song'])
        
        return recommended_music_names, recommended_music_posters
    except Exception as e:
        st.error(f"Error in text-based recommendation: {str(e)}")
        return [], []

st.header('Music Recommender System')

try:
    # Load the pickled data
    music = pickle.load(open('df.pkl', 'rb'))
    similarity = pickle.load(open('similarity.pkl', 'rb'))
except Exception as e:
    st.error(f"Error loading data files: {str(e)}")
    sys.exit(1)

# List of available songs
music_list = music['song'].values

# Song selection dropdown
selected_song = st.selectbox(
    "Type or select a song from the dropdown",
    music_list
)

# Algorithm selection
algorithm = st.radio(
    "Select recommendation algorithm:",
    ["Content-Based Filtering", "Text-Based Recommendation"]
)

# Display recommendations when the button is clicked
if st.button('Show Recommendation'):
    if algorithm == "Content-Based Filtering":
        recommended_music_names, recommended_music_posters = content_based_recommend(selected_song)
    else:  # Text-Based Recommendation
        recommended_music_names, recommended_music_posters = text_based_recommend(selected_song)
    
    if not recommended_music_names:
        st.warning("No recommendations could be generated. Please try again.")
    else:
        col1, col2, col3, col4, col5 = st.columns(5)
        
        # Display the recommended songs and their album covers
        for i, (name, poster) in enumerate(zip(recommended_music_names, recommended_music_posters)):
            with [col1, col2, col3, col4, col5][i]:
                st.text(name)
                st.image(poster)



