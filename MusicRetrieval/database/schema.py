# -*- coding: utf-8 -*-



def initialize_database(conn):
    """Khoi tao cac bang va rang buoc CSDL."""

    conn.execute("PRAGMA foreign_keys = ON")

    conn.executescript("""
        CREATE TABLE feature_config (
            config_id INTEGER PRIMARY KEY,
            sample_rate INTEGER NOT NULL,
            n_fft INTEGER NOT NULL,
            hop_length INTEGER NOT NULL,
            frame_length INTEGER NOT NULL,
            n_mfcc INTEGER NOT NULL,
            n_chroma INTEGER NOT NULL,
            roll_percent REAL NOT NULL,
            target_duration REAL NOT NULL,
            window_type TEXT NOT NULL,
            center_frames INTEGER NOT NULL,
            amplitude_normalization TEXT NOT NULL,
            feature_dimension INTEGER NOT NULL,
            library_version TEXT NOT NULL,
            parameters_json TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE tracks (
            track_id TEXT PRIMARY KEY,

            file_name TEXT NOT NULL,

            file_path TEXT NOT NULL UNIQUE,

            source_url TEXT,

            license_type TEXT,

            duration REAL NOT NULL,

            sample_rate INTEGER NOT NULL,

            channels INTEGER NOT NULL,

            primary_instrument TEXT,

            genre TEXT,

            category TEXT NOT NULL,

            file_hash TEXT NOT NULL UNIQUE,

            quality_metadata TEXT,

            status TEXT DEFAULT 'success',

            created_at TEXT DEFAULT CURRENT_TIMESTAMP,

            CHECK (duration > 0),
            CHECK (sample_rate = 22050),
            CHECK (channels = 1)
        );

        CREATE TABLE normalization_params (
            normalization_id INTEGER PRIMARY KEY,

            config_id INTEGER NOT NULL,

            mean_vector BLOB NOT NULL,

            std_vector BLOB NOT NULL,

            sample_count INTEGER NOT NULL,

            feature_dimension INTEGER NOT NULL,

            is_active INTEGER DEFAULT 1,

            created_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (config_id)
                REFERENCES feature_config(config_id),

            CHECK (sample_count > 0),
            CHECK (feature_dimension = 75),
            CHECK (length(mean_vector) = 300),
            CHECK (length(std_vector) = 300)
        );

        CREATE TABLE audio_features (
            track_id TEXT PRIMARY KEY,

            config_id INTEGER NOT NULL,

            mfcc_mean TEXT NOT NULL,
            mfcc_std TEXT NOT NULL,

            chroma_mean TEXT NOT NULL,
            chroma_std TEXT NOT NULL,

            centroid_mean REAL NOT NULL,
            centroid_std REAL NOT NULL,

            bandwidth_mean REAL NOT NULL,
            bandwidth_std REAL NOT NULL,

            rolloff_mean REAL NOT NULL,
            rolloff_std REAL NOT NULL,

            rms_mean REAL NOT NULL,
            rms_std REAL NOT NULL,

            tempo REAL NOT NULL,

            onset_mean REAL NOT NULL,
            onset_std REAL NOT NULL,

            raw_vector BLOB NOT NULL,

            normalized_vector BLOB,

            normalization_id INTEGER,

            extracted_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (track_id)
                REFERENCES tracks(track_id)
                ON DELETE CASCADE,

            FOREIGN KEY (config_id)
                REFERENCES feature_config(config_id),

            FOREIGN KEY (normalization_id)
                REFERENCES normalization_params(
                    normalization_id
                ),

            CHECK (length(raw_vector) = 300),

            CHECK (
                normalized_vector IS NULL
                OR length(normalized_vector) = 300
            )
        );

        CREATE INDEX idx_tracks_category
            ON tracks(category);

        CREATE INDEX idx_features_config
            ON audio_features(config_id);
    """)
