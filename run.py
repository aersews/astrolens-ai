import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal, stats
from scipy.optimize import curve_fit
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import lightkurve as lk
import astropy
from astropy.timeseries import BoxLeastSquares
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# %% [markdown]
# # Module 1: Light Curve Preprocessing

# %% [code]
class LightCurvePreprocessor:
    """
    Module 1: Preprocess raw TESS light curves
    """
    def __init__(self):
        self.scaler = StandardScaler()
    
    def clean_and_normalize(self, time, flux, flux_err=None):
        """
        Clean and normalize light curve data
        """
        # Remove NaN values
        mask = ~np.isnan(flux) & ~np.isnan(time)
        time = time[mask]
        flux = flux[mask]
        if flux_err is not None:
            flux_err = flux_err[mask]
        
        # Median normalization
        flux = flux / np.median(flux)
        
        # Sigma clipping
        mean, std = np.mean(flux), np.std(flux)
        clip_mask = np.abs(flux - mean) < 3 * std
        time = time[clip_mask]
        flux = flux[clip_mask]
        if flux_err is not None:
            flux_err = flux_err[clip_mask]
        
        # Standardize flux
        flux_norm = (flux - np.mean(flux)) / np.std(flux)
        
        return time, flux_norm, flux_err
    
    def detrend_light_curve(self, time, flux, window_length=0.5):
        """
        Remove long-term trends using Savitzky-Golay filter
        """
        from scipy.signal import savgol_filter
        
        # Sort by time
        sort_idx = np.argsort(time)
        time = time[sort_idx]
        flux = flux[sort_idx]
        
        # Apply Savitzky-Golay filter
        window = int(len(time) * window_length)
        window = window if window % 2 == 1 else window + 1
        window = min(window, len(time) - 1 if len(time) % 2 == 0 else len(time) - 2)
        
        if window > 1:
            trend = savgol_filter(flux, window_length=window, polyorder=3)
            flux_detrended = flux - trend
        else:
            flux_detrended = flux
        
        return time, flux_detrended
    
    def remove_outliers(self, time, flux, sigma=5):
        """
        Remove outliers using sigma clipping
        """
        mean = np.median(flux)
        std = np.std(flux)
        mask = np.abs(flux - mean) < sigma * std
        return time[mask], flux[mask]

# %% [markdown]
# # Module 2: AI Noise Reduction with Denoising Autoencoder

# %% [code]
class DenoisingAutoencoder:
    """
    Module 2: AI-based noise reduction using Denoising Autoencoder
    """
    def __init__(self, sequence_length=100):
        self.sequence_length = sequence_length
        self.model = None
        
    def build_autoencoder(self):
        """
        Build a simple but effective denoising autoencoder
        """
        input_layer = layers.Input(shape=(self.sequence_length, 1))
        
        # Encoder
        x = layers.Conv1D(64, 7, padding='same', activation='relu')(input_layer)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)  # 50
        
        x = layers.Conv1D(32, 5, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)  # 25
        
        # Bottleneck
        x = layers.Conv1D(16, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        # Decoder
        x = layers.Conv1D(32, 3, padding='same', activation='relu')(x)
        x = layers.UpSampling1D(2)(x)  # 50
        x = layers.Conv1D(32, 5, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Conv1D(64, 3, padding='same', activation='relu')(x)
        x = layers.UpSampling1D(2)(x)  # 100
        x = layers.Conv1D(64, 7, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        # Output layer
        output_layer = layers.Conv1D(1, 3, padding='same', activation='linear')(x)
        
        self.model = Model(input_layer, output_layer)
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), 
                          loss='mse')
        
        return self.model
    
    def create_noisy_sequences(self, clean_data, noise_factor=0.1):
        """
        Create noisy version of clean data for training
        """
        noisy_data = clean_data + noise_factor * np.random.normal(0, 1, clean_data.shape)
        return noisy_data
    
    def denoise_light_curve(self, noisy_light_curve):
        """
        Denoise a light curve using the trained autoencoder
        """
        # Ensure correct shape
        if len(noisy_light_curve.shape) == 1:
            noisy_light_curve = noisy_light_curve.reshape(-1, 1)
        
        # Pad or truncate to sequence length
        if len(noisy_light_curve) < self.sequence_length:
            padding = np.zeros((self.sequence_length - len(noisy_light_curve), 1))
            noisy_light_curve = np.vstack([noisy_light_curve, padding])
        else:
            noisy_light_curve = noisy_light_curve[:self.sequence_length]
        
        # Reshape for model
        noisy_light_curve = noisy_light_curve.reshape(1, self.sequence_length, 1)
        
        # Denoise
        denoised = self.model.predict(noisy_light_curve, verbose=0)
        
        return denoised.flatten()

# Generate synthetic training data for autoencoder
def generate_synthetic_light_curves(n_samples=1000, sequence_length=100):
    """
    Generate synthetic light curves for training the denoising autoencoder
    """
    light_curves = []
    
    for _ in range(n_samples):
        # Start with flat baseline
        lc = np.zeros(sequence_length) + np.random.normal(0, 0.01, sequence_length)
        
        # Add random transits
        n_transits = np.random.randint(0, 3)
        for _ in range(n_transits):
            transit_start = np.random.randint(0, sequence_length - 10)
            transit_duration = np.random.randint(3, 8)
            depth = np.random.uniform(0.005, 0.02)
            lc[transit_start:transit_start+transit_duration] -= depth
        
        # Add stellar variability (sinusoidal)
        freq = np.random.uniform(0.1, 0.5)
        amp = np.random.uniform(0, 0.005)
        lc += amp * np.sin(2 * np.pi * freq * np.arange(sequence_length))
        
        light_curves.append(lc)
    
    return np.array(light_curves)

# %% [markdown]
# # Module 3: Transit Candidate Detection with BLS

# %% [code]
class TransitDetector:
    """
    Module 3: Box Least Squares (BLS) transit detection
    """
    def __init__(self, period_min=0.5, period_max=10, n_periods=1000):
        self.period_min = period_min
        self.period_max = period_max
        self.n_periods = n_periods
    
    def detect_transits(self, time, flux):
        """
        Detect transit candidates using BLS algorithm
        """
        # Make sure time and flux are numpy arrays
        time = np.array(time)
        flux = np.array(flux)
        
        # Sort by time
        sort_idx = np.argsort(time)
        time = time[sort_idx]
        flux = flux[sort_idx]
        
        # Ensure flux length matches time
        if len(flux) != len(time):
            min_len = min(len(flux), len(time))
            time = time[:min_len]
            flux = flux[:min_len]
        
        # Create BLS model
        bls = BoxLeastSquares(time, flux)
        
        # Search for periods
        n_periods = min(self.n_periods, len(time)//2)
        periods = np.linspace(self.period_min, self.period_max, n_periods)
        results = bls.power(periods, duration=0.1)
        
        # Find best period
        best_idx = np.argmax(results.power)
        best_period = results.period[best_idx]
        best_duration = results.duration[best_idx]
        
        # Get transit time from results
        if hasattr(results, 'transit_time'):
            transit_time = results.transit_time[best_idx]
        else:
            # Estimate transit time from the folded light curve
            phase, folded_flux = self.fold_light_curve(time, flux, best_period)
            # Find minimum in folded light curve
            min_idx = np.argmin(folded_flux)
            transit_time = phase[min_idx] * best_period
        
        # Create transit model with proper parameters
        try:
            # Try to compute model
            transit_model = bls.model(time, best_period, best_duration, transit_time=transit_time)
            transit_depth = np.abs(np.min(transit_model) - np.median(flux))
        except:
            # If model fails, use folded light curve method
            phase, folded_flux = self.fold_light_curve(time, flux, best_period)
            # Bin the folded light curve
            n_bins = 50
            bin_edges = np.linspace(0, 1, n_bins + 1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            binned_flux = []
            for i in range(n_bins):
                mask = (phase >= bin_edges[i]) & (phase < bin_edges[i+1])
                if np.sum(mask) > 0:
                    binned_flux.append(np.median(flux[mask]))
                else:
                    binned_flux.append(np.median(flux))
            
            binned_flux = np.array(binned_flux)
            transit_depth = np.abs(np.min(binned_flux) - np.median(binned_flux))
            
            # Create model from binned data
            transit_model = np.ones_like(time) * np.median(flux)
            # Find transit phase
            min_phase_idx = np.argmin(binned_flux)
            min_phase = bin_centers[min_phase_idx]
            # Mark transit region
            transit_mask = (phase >= min_phase - 0.05) & (phase <= min_phase + 0.05)
            transit_model[transit_mask] = np.min(binned_flux)
        
        # Find transit times using the period
        median_flux = np.median(flux)
        threshold = median_flux - 0.2 * np.abs(transit_depth)
        transit_mask = transit_model < threshold
        
        # Find transit times
        transit_indices = np.where(transit_mask)[0]
        transit_times = []
        if len(transit_indices) > 0:
            # Group consecutive indices
            groups = []
            current_group = [transit_indices[0]]
            for i in range(1, len(transit_indices)):
                if transit_indices[i] == transit_indices[i-1] + 1:
                    current_group.append(transit_indices[i])
                else:
                    groups.append(current_group)
                    current_group = [transit_indices[i]]
            groups.append(current_group)
            
            # Take the middle of each group as transit time
            for group in groups:
                if len(group) > 1:
                    mid_idx = group[len(group)//2]
                    transit_times.append(time[mid_idx])
                else:
                    transit_times.append(time[group[0]])
        
        # If no transit times found, estimate from period
        if len(transit_times) == 0:
            # Use the first transit time from the model
            transit_times = [transit_time]
        
        return {
            'period': best_period,
            'duration': best_duration,
            'depth': np.abs(transit_depth),
            'transit_times': np.array(transit_times),
            'power': results.power[best_idx],
            'model': transit_model
        }
    
    def fold_light_curve(self, time, flux, period, t0=0):
        """
        Fold light curve at the given period
        """
        phase = ((time - t0) / period) % 1
        sort_idx = np.argsort(phase)
        return phase[sort_idx], flux[sort_idx]

# %% [markdown]
# # Module 4: AI Classification

# %% [code]
class ExoplanetClassifier:
    """
    Module 4: CNN classifier for exoplanet detection
    """
    def __init__(self, sequence_length=100, num_classes=6):
        self.sequence_length = sequence_length
        self.num_classes = num_classes
        self.model = None
        self.class_names = ['Planet Transit', 'Binary Eclipse', 'Blend', 
                           'Variable Star', 'Noise', 'Unknown']
    
    def build_model(self):
        """
        Build a simple CNN
        """
        input_layer = layers.Input(shape=(self.sequence_length, 1))
        
        x = layers.Conv1D(32, 5, padding='same', activation='relu')(input_layer)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Conv1D(64, 5, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Conv1D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(32, activation='relu')(x)
        
        output_layer = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(input_layer, output_layer)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def prepare_transit_segments(self, time, flux, transit_times, duration):
        """
        Extract transit segments for classification
        """
        segments = []
        half_duration = duration / 2
        
        if len(transit_times) == 0:
            return np.array([])
        
        for tt in transit_times[:3]:
            # Find indices around transit
            idx = np.where((time >= tt - half_duration) & 
                          (time <= tt + half_duration))[0]
            
            if len(idx) > 0:
                if len(idx) >= self.sequence_length:
                    segment = flux[idx[:self.sequence_length]]
                else:
                    # Pad if too short
                    segment = np.pad(flux[idx], 
                                    (0, self.sequence_length - len(idx)), 
                                    'constant', constant_values=np.median(flux))
                segments.append(segment)
        
        if len(segments) > 0:
            return np.array(segments)
        return np.array([])
    
    def generate_synthetic_data(self, n_samples=1500):
        """
        Generate synthetic training data for classification
        """
        X = []
        y = []
        
        samples_per_class = n_samples // self.num_classes
        
        for class_idx in range(self.num_classes):
            for _ in range(samples_per_class):
                lc = np.random.normal(0, 0.005, self.sequence_length)
                
                if class_idx == 0:  # Planet Transit
                    depth = np.random.uniform(0.02, 0.06)
                    duration = np.random.randint(4, 12)
                    start = np.random.randint(5, self.sequence_length - duration - 5)
                    for i in range(start, start+duration):
                        progress = (i - start) / duration
                        depth_factor = 1 - (2*progress - 1)**2
                        lc[i] -= depth * depth_factor
                    
                elif class_idx == 1:  # Binary Eclipse
                    depth = np.random.uniform(0.08, 0.3)
                    duration = np.random.randint(3, 8)
                    start = np.random.randint(5, self.sequence_length - duration - 5)
                    for i in range(start, start+duration):
                        progress = (i - start) / duration
                        depth_factor = 1 - (2*progress - 1)**2
                        lc[i] -= depth * depth_factor
                    
                elif class_idx == 2:  # Blend
                    depth1 = np.random.uniform(0.01, 0.025)
                    depth2 = np.random.uniform(0.01, 0.025)
                    dur1 = np.random.randint(3, 6)
                    dur2 = np.random.randint(3, 6)
                    start1 = np.random.randint(5, self.sequence_length//2 - dur1 - 5)
                    start2 = np.random.randint(self.sequence_length//2 + 5, self.sequence_length - dur2 - 5)
                    lc[start1:start1+dur1] -= depth1
                    lc[start2:start2+dur2] -= depth2
                    
                elif class_idx == 3:  # Variable Star
                    freq = np.random.uniform(0.05, 0.3)
                    amp = np.random.uniform(0.01, 0.05)
                    lc += amp * np.sin(2 * np.pi * freq * np.arange(self.sequence_length))
                    
                elif class_idx == 4:  # Pure Noise
                    lc = np.random.normal(0, 0.015, self.sequence_length)
                    
                else:  # Unknown
                    lc = np.random.normal(0, 0.02, self.sequence_length)
                    n_spikes = np.random.randint(0, 5)
                    for _ in range(n_spikes):
                        spike_pos = np.random.randint(0, self.sequence_length)
                        lc[spike_pos] += np.random.normal(0, 0.03)
                
                X.append(lc)
                y.append(class_idx)
        
        X = np.array(X).reshape(-1, self.sequence_length, 1)
        y = keras.utils.to_categorical(y, self.num_classes)
        
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        return X, y

# %% [markdown]
# # Module 5: Parameter Estimation

# %% [code]
class ParameterEstimator:
    """
    Module 5: Estimate exoplanet parameters
    """
    def __init__(self):
        self.planet_radius = None
    
    def estimate_parameters(self, time, flux, transit_detection):
        """
        Estimate planetary parameters
        """
        params = {
            'period': transit_detection['period'],
            'duration': transit_detection['duration'],
            'depth': transit_detection['depth'],
            'mid_transit_time': transit_detection['transit_times'][0] if len(transit_detection['transit_times']) > 0 else 0,
            'snr': self.calculate_snr(transit_detection),
            'planet_radius_earth': self.estimate_planet_radius(transit_detection),
            'transit_duration_hours': transit_detection['duration'] * 24,
        }
        
        return params
    
    def calculate_snr(self, transit_detection):
        """
        Calculate Signal-to-Noise Ratio
        """
        depth = transit_detection['depth']
        power = transit_detection['power']
        if power > 0:
            return np.sqrt(power) * 10
        return depth * 100
    
    def estimate_planet_radius(self, transit_detection):
        """
        Estimate planet radius using Rp/Rs = sqrt(depth)
        """
        depth = transit_detection['depth']
        if depth > 0 and depth < 1:
            Rp_Rs = np.sqrt(depth)
            planet_radius_earth = Rp_Rs * 109.2
            return min(planet_radius_earth, 20)
        return 0

# %% [markdown]
# # Main Pipeline: AstroLens AI System

# %% [code]
class AstroLensAI:
    """
    Main pipeline integrating all modules
    """
    def __init__(self):
        self.preprocessor = LightCurvePreprocessor()
        self.autoencoder = DenoisingAutoencoder(sequence_length=100)
        self.detector = TransitDetector()
        self.classifier = ExoplanetClassifier(sequence_length=100)
        self.estimator = ParameterEstimator()
        
        # Build and initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """
        Initialize and train models with synthetic data
        """
        print("Building denoising autoencoder...")
        self.autoencoder.build_autoencoder()
        
        print("Generating training data for autoencoder...")
        clean_data = generate_synthetic_light_curves(500, self.autoencoder.sequence_length)
        noisy_data = self.autoencoder.create_noisy_sequences(clean_data)
        
        clean_data_reshaped = clean_data.reshape(-1, self.autoencoder.sequence_length, 1)
        noisy_data_reshaped = noisy_data.reshape(-1, self.autoencoder.sequence_length, 1)
        
        print("Training denoising autoencoder...")
        self.autoencoder.model.fit(
            noisy_data_reshaped,
            clean_data_reshaped,
            epochs=10,
            batch_size=32,
            verbose=1
        )
        
        print("\nBuilding classifier...")
        self.classifier.build_model()
        
        print("Generating training data for classifier...")
        X_train, y_train = self.classifier.generate_synthetic_data(1800)
        X_test, y_test = self.classifier.generate_synthetic_data(300)
        
        callbacks = [
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)
        ]
        
        print("Training classifier...")
        history = self.classifier.model.fit(
            X_train, y_train,
            epochs=30,
            batch_size=64,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n✅ All models initialized successfully!")
        print(f"Final training accuracy: {history.history['accuracy'][-1]:.3f}")
        print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.3f}")
    
    def process_light_curve(self, time, flux):
        """
        Complete processing pipeline
        """
        # Store original data
        original_time = np.array(time)
        original_flux = np.array(flux)
        
        # Step 1: Preprocess
        time, flux_clean, _ = self.preprocessor.clean_and_normalize(original_time, original_flux)
        time, flux_detrend = self.preprocessor.detrend_light_curve(time, flux_clean)
        time, flux_outlier_removed = self.preprocessor.remove_outliers(time, flux_detrend)
        
        # Step 2: Denoise
        max_len = min(len(flux_outlier_removed), self.autoencoder.sequence_length)
        flux_for_denoising = flux_outlier_removed[:max_len]
        
        if len(flux_for_denoising) < self.autoencoder.sequence_length:
            flux_for_denoising = np.pad(flux_for_denoising, 
                                       (0, self.autoencoder.sequence_length - len(flux_for_denoising)), 
                                       'constant', constant_values=0)
        
        flux_denoised_full = self.autoencoder.denoise_light_curve(flux_for_denoising)
        
        # Truncate denoised to match time length
        if len(flux_denoised_full) > len(time):
            flux_denoised = flux_denoised_full[:len(time)]
        else:
            # Pad if needed
            flux_denoised = np.pad(flux_denoised_full, (0, len(time) - len(flux_denoised_full)), 
                                  'constant', constant_values=0)
        
        # Step 3: Detect transits
        detection = self.detector.detect_transits(time, flux_denoised)
        
        # Step 4: Classify
        transit_segments = self.classifier.prepare_transit_segments(
            time, flux_denoised, 
            detection['transit_times'], 
            detection['duration']
        )
        
        if len(transit_segments) > 0:
            predictions = self.classifier.model.predict(
                transit_segments.reshape(-1, self.classifier.sequence_length, 1), 
                verbose=0
            )
            classification = np.argmax(predictions[0])
            confidence = np.max(predictions[0])
        else:
            classification = 4  # Noise
            confidence = 0.5
        
        # Step 5: Estimate parameters
        params = self.estimator.estimate_parameters(time, flux_denoised, detection)
        params['classification'] = self.classifier.class_names[classification]
        params['confidence'] = confidence
        
        # Ensure all arrays have consistent lengths
        min_len = min(len(time), len(flux_denoised))
        
        return {
            'time': time[:min_len],
            'flux_raw': original_flux[:min_len],
            'flux_cleaned': flux_outlier_removed[:min_len] if len(flux_outlier_removed) >= min_len else np.pad(flux_outlier_removed, (0, min_len - len(flux_outlier_removed)), 'constant', constant_values=0),
            'flux_denoised': flux_denoised[:min_len],
            'detection': detection,
            'classification': classification,
            'confidence': confidence,
            'parameters': params
        }
    
    def visualize_pipeline(self, results):
        """
        Create comprehensive visualization
        """
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('AstroLens AI: Complete Pipeline Visualization', fontsize=16)
        
        # Get consistent lengths
        time = results['time']
        min_len = len(time)
        
        # Raw vs cleaned
        ax1 = axes[0, 0]
        ax1.plot(time, results['flux_raw'][:min_len], 'b-', alpha=0.5, label='Raw')
        ax1.plot(time, results['flux_cleaned'][:min_len], 'r-', alpha=0.7, label='Cleaned')
        ax1.set_title('Raw vs Cleaned Light Curve')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Normalized Flux')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Denoised curve
        ax2 = axes[0, 1]
        ax2.plot(time, results['flux_denoised'][:min_len], 'g-')
        ax2.set_title('Denoised Light Curve')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Normalized Flux')
        ax2.grid(True, alpha=0.3)
        
        # Transit detection
        ax3 = axes[1, 0]
        ax3.plot(time, results['flux_denoised'][:min_len], 'b-', alpha=0.5)
        if 'model' in results['detection']:
            model_len = min(len(results['detection']['model']), min_len)
            ax3.plot(time[:model_len], 
                    results['detection']['model'][:model_len], 'r-', 
                    linewidth=2, label='BLS Model')
        ax3.set_title('Transit Detection with BLS')
        ax3.set_xlabel('Time')
        ax3.set_ylabel('Normalized Flux')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Folded light curve
        ax4 = axes[1, 1]
        if 'period' in results['detection']:
            phase, folded_flux = self.detector.fold_light_curve(
                time, 
                results['flux_denoised'][:min_len], 
                results['detection']['period']
            )
            ax4.scatter(phase, folded_flux, s=1, alpha=0.5)
            ax4.set_title(f'Folded Light Curve (Period = {results["detection"]["period"]:.3f} days)')
            ax4.set_xlabel('Phase')
            ax4.set_ylabel('Normalized Flux')
            ax4.grid(True, alpha=0.3)
        
        # Classification result
        ax5 = axes[2, 0]
        class_names = ['Planet', 'Binary', 'Blend', 'Variable', 'Noise', 'Unknown']
        colors = ['green' if i == results['classification'] else 'gray' for i in range(6)]
        ax5.bar(class_names, [0.2 if i == results['classification'] else 0.1 for i in range(6)], color=colors)
        ax5.set_title(f'Classification: {class_names[results["classification"]]} (Confidence: {results["confidence"]:.2%})')
        ax5.set_xlabel('Class')
        ax5.set_ylabel('Probability')
        ax5.set_ylim(0, 1)
        ax5.set_xticklabels(class_names, rotation=45)
        
        # Parameter estimation
        ax6 = axes[2, 1]
        params_text = f"""
        Period: {results['parameters']['period']:.3f} days
        Duration: {results['parameters']['duration']:.3f} days
        Depth: {results['parameters']['depth']:.4f}
        SNR: {results['parameters']['snr']:.1f}
        Planet Radius: {results['parameters']['planet_radius_earth']:.1f} R_Earth
        """
        ax6.text(0.1, 0.5, params_text, transform=ax6.transAxes, 
                fontsize=12, verticalalignment='center')
        ax6.set_title('Estimated Parameters')
        ax6.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return fig

# Generate test data
def generate_test_light_curve(has_transit=True, n_points=300):
    """
    Generate a test light curve
    """
    time = np.linspace(0, 10, n_points)
    flux = np.random.normal(0, 0.005, n_points)
    
    if has_transit:
        # Add transit signal
        transit_start = int(n_points * 0.25)
        transit_duration = int(n_points * 0.05)
        depth = 0.03
        for i in range(transit_start, transit_start+transit_duration):
            progress = (i - transit_start) / transit_duration
            depth_factor = 1 - (2*progress - 1)**2
            flux[i] -= depth * depth_factor
        
        # Add a second transit
        transit_start2 = int(n_points * 0.55)
        for i in range(transit_start2, transit_start2+transit_duration):
            progress = (i - transit_start2) / transit_duration
            depth_factor = 1 - (2*progress - 1)**2
            flux[i] -= depth * 0.7 * depth_factor
    
    return time, flux

# %% [markdown]
# # Run the Pipeline

# %% [code]
# Initialize AstroLens
print("="*60)
print("🚀 Initializing AstroLens AI System")
print("="*60)

astro_lens = AstroLensAI()

# Test with a synthetic light curve
print("\n" + "="*60)
print("📊 Testing on Synthetic Light Curve")
print("="*60)

time, flux = generate_test_light_curve(has_transit=True, n_points=300)

# Process the light curve
results = astro_lens.process_light_curve(time, flux)

# Display results
print("\n" + "="*50)
print("📈 AstroLens AI Results")
print("="*50)
print(f"🔍 Classification: {results['parameters']['classification']}")
print(f"📊 Confidence: {results['confidence']:.2%}")
print(f"🔄 Period: {results['parameters']['period']:.3f} days")
print(f"🪐 Planet Radius: {results['parameters']['planet_radius_earth']:.1f} Earth radii")
print(f"📡 SNR: {results['parameters']['snr']:.1f}")
print("="*50 + "\n")

# Visualize results
astro_lens.visualize_pipeline(results)

# %% [markdown]
# # Complete Test Suite

# %% [code]
def run_complete_tests():
    """
    Run comprehensive tests
    """
    print("\n" + "="*60)
    print("🧪 Running Complete Test Suite")
    print("="*60 + "\n")
    
    test_cases = [
        ("Planet Transit", True, False),
        ("Noise Only", False, False),
        ("Binary Eclipse", True, True)
    ]
    
    for name, has_transit, is_binary in test_cases:
        print(f"Test: {name}")
        print("-"*40)
        
        time, flux = generate_test_light_curve(has_transit=has_transit, n_points=300)
        
        if is_binary:
            start = int(len(flux)*0.25)
            for i in range(start, start+15):
                progress = (i - start) / 15
                depth_factor = 1 - (2*progress - 1)**2
                flux[i] -= 0.15 * depth_factor
        
        results = astro_lens.process_light_curve(time, flux)
        
        print(f"  Classification: {results['parameters']['classification']}")
        print(f"  Confidence: {results['confidence']:.2%}")
        if 'period' in results['parameters']:
            print(f"  Period: {results['parameters']['period']:.3f} days")
        print(f"  SNR: {results['parameters']['snr']:.1f}")
        print()

# Run tests
run_complete_tests()

print("\n" + "="*60)
print("✅ AstroLens AI System Ready!")
print("="*60)