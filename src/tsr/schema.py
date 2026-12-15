"""The KuaiRand-Pure tables as this project uses them, and the names of the files in the download.

The column names follow the dataset's own documentation as the author remembers it; the loader (`tsr.data`) checks the
columns it needs and fails with a clear message when one is missing, so a wrong assumption shows up on the first real run
(the Kaggle kernel), not as a silently empty feature.
"""

from __future__ import annotations

# files inside the KuaiRand-Pure archive (data/ directory)
FILE_STANDARD_EARLY = "log_standard_4_08_to_4_21_pure.csv"
FILE_STANDARD_LATE = "log_standard_4_22_to_5_08_pure.csv"
FILE_RANDOM = "log_random_4_22_to_5_08_pure.csv"
FILE_USERS = "user_features_pure.csv"
FILE_VIDEOS_BASIC = "video_features_basic_pure.csv"
FILE_VIDEOS_STAT = "video_features_statistic_pure.csv"

LOG_COLUMNS = [
    "user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like", "is_follow", "is_comment",
    "is_forward", "is_hate", "long_view", "play_time_ms", "duration_ms", "profile_stay_time", "comment_stay_time",
    "is_profile_enter", "is_rand", "tab",
]  # fmt: skip
LOG_REQUIRED = ["user_id", "video_id", "date", "time_ms", "is_click", "is_like", "long_view", "is_rand", "tab"]

USER_CATEGORICAL = [
    "user_active_degree", "is_live_streamer", "is_video_author", "follow_user_num_range", "fans_user_num_range",
    "friend_user_num_range", "register_days_range", "onehot_feat0", "onehot_feat1", "onehot_feat2", "onehot_feat3",
]  # fmt: skip
USER_COLUMNS = ["user_id", *USER_CATEGORICAL]

VIDEO_COLUMNS = ["video_id", "author_id", "video_type", "upload_dt", "video_duration", "tag", "music_type"]
VIDEO_CATEGORICAL = ["author_id", "video_type", "tag", "music_type"]

# feedback signals used as targets: click means a valid play
TARGETS = ("is_click", "long_view", "is_like")
