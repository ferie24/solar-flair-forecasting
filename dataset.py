import h5py
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np


def create_aligned_samples(
    timestamps: pd.DatetimeIndex,
    flares_df: pd.DataFrame,
    lookback_hours: int = 12,
    step_hours: int = 1,
    horizon_hours: int = 24,
) -> pd.DataFrame:
    """
    Erzeugt gültige Sample-Zeitpunkte t0, prüft ob alle T Vorgänger-Frames
    lückenlos existieren und weist das binäre Label für [t0, t0 + 24h] zu.
    """
    # Nur starke Flares (M- und X-Klasse) als positive Events werten
    major_flares = flares_df[flares_df["class"].str.startswith(("M", "X"))].copy()
    flare_starts = pd.to_datetime(major_flares["start_time"]).values

    available_set = set(timestamps)
    samples = []

    for t0 in timestamps:
        # 1. Prüfen, ob alle T historischen Zeitpunkte vorhanden sind
        seq_times = [
            t0 - pd.Timedelta(hours=h)
            for h in range(lookback_hours - step_hours, -1, -step_hours)
        ]
        if not all(ts in available_set for ts in seq_times):
            continue

        # 2. Prüfen, ob im Vorhersagehorizont (t0, t0 + 24h] ein M/X-Flare beginnt
        window_end = t0 + pd.Timedelta(hours=horizon_hours)
        has_flare = np.any(
            (flare_starts > np.datetime64(t0))
            & (flare_starts <= np.datetime64(window_end))
        )

        samples.append(
            {"t0": t0, "seq_times": seq_times, "label": int(has_flare), "year": t0.year}
        )

    df_samples = pd.DataFrame(samples)

    # 3. Strikter zeitlicher Split nach Jahren (verhindert Data Leakage)
    df_samples["split"] = np.select(
        [
            df_samples["year"] <= 2016,
            df_samples["year"] == 2017,
            df_samples["year"] >= 2018,
        ],
        ["train", "val", "test"],
        default="train",
    )
    return df_samples


class SDOFlareDataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        samples_df: pd.DataFrame,
        channel_names: list[str],
        augment: bool = False,
    ):
        self.h5_path = h5_path
        self.samples = samples_df.reset_index(drop=True)
        self.channel_names = channel_names
        self.augment = augment
        self.h5_file = None  # Lazy-Opening für Multi-Worker DataLoader

    def _init_h5(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r", swmr=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._init_h5()
        row = self.samples.iloc[idx]
        seq_times = row["seq_times"]
        label = row["label"]

        frames = []
        for ts in seq_times:
            key = ts.strftime("%Y-%m-%dT%H:%M:%S")
            # Erwartete Shape im HDF5: [C, H, W]
            raw_frame = self.h5_file["frames"][key][:]
            norm_frame = normalize_sdo_frame(raw_frame, self.channel_names)
            frames.append(norm_frame)

        # Stapeln zu 4D-Tensor: [T, C, H, W]
        video_tensor = torch.from_numpy(np.stack(frames, axis=0))

        # Konsistente räumliche Augmentation über alle T Zeitschritte hinweg
        if self.augment:
            if torch.rand(1).item() > 0.5:
                video_tensor = torch.flip(video_tensor, dims=[-1])  # Horizontal
            if torch.rand(1).item() > 0.5:
                video_tensor = torch.flip(video_tensor, dims=[-2])  # Vertikal
            k = torch.randint(0, 4, (1,)).item()
            if k > 0:
                video_tensor = torch.rot90(video_tensor, k=k, dims=[-2, -1])

        return video_tensor, torch.tensor(label, dtype=torch.float32)


def normalize_sdo_frame(frame: np.ndarray, channel_names: list[str]) -> np.ndarray:
    """
    Normalisiert einen Multi-Channel-Frame [C, H, W] physikalisch sinnvoll.
    """
    normed = np.zeros_like(frame, dtype=np.float32)

    for idx, ch in enumerate(channel_names):
        img = np.nan_to_num(frame[idx], nan=0.0)

        if ch.startswith("HMI"):
            # Magnetfeldstärke auf [-2000, 2000] Gauss begrenzen und auf [-1, 1] skalieren
            img = np.clip(img, -2000.0, 2000.0) / 2000.0
        else:
            # EUV-Intensitäten (AIA) sind stark rechtsschief -> Log-Skalierung
            img = np.clip(img, 0.0, None)
            img = np.log1p(img)
            # Empirischer Max-Wert nach log1p für 256x256 SDO-Daten liegt bei ~10.0
            img = img / 10.0

        normed[idx] = img

    return normed
