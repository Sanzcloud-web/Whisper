# 🎙️ Whisper Real-Time Transcription

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![OpenAI Whisper](https://img.shields.io/badge/OpenAI-Whisper-orange.svg)

**Système de transcription audio en temps réel haute performance basé sur OpenAI Whisper avec traitement parallèle.**

Whisper Real-Time Transcription est une solution robuste et optimisée pour la transcription automatique de la parole en texte, conçue pour les environnements exigeants tels que les cours magistraux, conférences et réunions. Le système utilise un traitement parallèle avancé pour garantir des performances optimales.

---

## 📋 Table des matières

- [Fonctionnalités](#-fonctionnalités)
- [Prérequis techniques](#-prérequis-techniques)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Technologies](#-technologies)
- [Structure du projet](#-structure-du-projet)
- [Architecture](#-architecture)
- [Configuration avancée](#-configuration-avancée)
- [Contribution](#-contribution)
- [Licence](#-licence)

---

## ✨ Fonctionnalités

### Transcription en temps réel
- **Enregistrement audio continu** avec buffer circulaire optimisé
- **Traitement parallèle** utilisant ThreadPoolExecutor (2 workers par défaut)
- **Latence minimale** grâce à l'architecture non-bloquante
- **Gestion intelligente** de la mémoire et des ressources audio

### Transcription de fichiers
- Support de multiples formats audio (MP3, WAV, M4A, OGG, etc.)
- Génération de timestamps précis pour chaque segment
- Export au format JSON structuré et TXT simple

### Gestion de sessions
- Identification unique de chaque session avec timestamp
- Métadonnées complètes (modèle, langue, statut, durée)
- Historique complet des transcriptions
- Système de nettoyage automatique des fichiers temporaires

### Optimisations avancées
- **Qualité audio élevée** : Échantillonnage 44.1kHz
- **Filtrage d'artefacts** : Suppression automatique des bruits parasites
- **Thread-safe** : Accès concurrent sécurisé aux fichiers JSON
- **Gestion d'erreurs robuste** : Récupération automatique en cas de défaillance

---

## 🔧 Prérequis techniques

### Système d'exploitation
- Linux (Debian/Ubuntu recommandé)
- macOS 10.14+
- Windows 10/11 (avec quelques adaptations)

### Logiciels requis
- **Python** 3.8 ou supérieur
- **pip** (gestionnaire de paquets Python)
- **PortAudio** (backend audio pour PyAudio)

### Configuration matérielle recommandée
- **Processeur** : CPU multi-cœur (Intel i5/i7 ou AMD Ryzen 5/7+)
- **RAM** : Minimum 8 GB (16 GB recommandé pour le modèle `large`)
- **Stockage** : 5 GB d'espace libre pour les modèles Whisper
- **Microphone** : Tout périphérique audio compatible (USB, intégré, etc.)

### GPU (Optionnel)
- CUDA-compatible GPU pour l'accélération (NVIDIA)
- Configuration automatique en mode CPU si GPU non disponible

---

## 📦 Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/Sanzcloud-web/Whisper.git
cd Whisper
```

### 2. Installer PortAudio (backend audio)

#### Sur Ubuntu/Debian
```bash
sudo apt-get update
sudo apt-get install portaudio19-dev python3-pyaudio
```

#### Sur macOS
```bash
brew install portaudio
```

#### Sur Windows
```bash
# PyAudio est généralement installé via pip avec un binaire précompilé
# Aucune action supplémentaire requise
```

### 3. Installer les dépendances Python

```bash
pip install -r requirements.txt
```

**Contenu de `requirements.txt` :**
```
openai-whisper
pyaudio
```

### 4. Télécharger le modèle Whisper

Lors de la première exécution, le modèle sera automatiquement téléchargé. Pour pré-télécharger :

```bash
python -c "import whisper; whisper.load_model('large')"
```

**Tailles des modèles disponibles :**
- `tiny` : ~39 MB (le plus rapide, moins précis)
- `base` : ~74 MB
- `small` : ~244 MB
- `medium` : ~769 MB
- `large` : ~1.5 GB (recommandé pour la meilleure qualité)

---

## 🚀 Utilisation

### Mode 1 : Transcription en temps réel

Lance l'enregistrement continu et la transcription parallèle :

```bash
python main.py
```

**Workflow :**
1. Le système démarre l'enregistrement audio continu
2. Des segments de 10 secondes sont extraits toutes les 3 secondes
3. 2 threads parallèles transcrivent simultanément
4. Les résultats sont sauvegardés en temps réel dans un fichier JSON

**Arrêt :** `Ctrl+C` (finalise proprement la session)

**Sortie :**
```
📁 Dossier: transcription/
📄 Fichier JSON: transcription/session_20250908_155429.json
🚀 2 threads de transcription en parallèle
Segments analysés toutes les 3 secondes...
```

### Mode 2 : Transcription de fichiers audio

Transcrit un fichier audio existant :

```bash
python transcribe_file.py chemin/vers/fichier.mp3
```

**Formats supportés :**
- MP3, WAV, M4A, OGG, FLAC, AAC, WMA

**Exemple :**
```bash
python transcribe_file.py /home/user/conference_2024.mp3
```

**Sortie :**
```
📄 Transcription sauvée:
   JSON: transcription/conference_2024_20250908_160512.json
   TXT:  transcription/conference_2024_20250908_160512.txt
```

### Mode 3 : Lister les sessions

Affiche toutes les sessions de transcription sauvegardées :

```bash
python list_sessions.py
```

**Exemple de sortie :**
```
📁 3 session(s) trouvée(s) :

📄 session_20250908_155429.json
   📅 Début: 2025-09-08 15:54:29
   📊 Status: completed
   🤖 Modèle: large
   💬 Transcriptions: 127
```

---

## 🛠️ Technologies

### Stack principal
| Technologie | Version | Usage |
|------------|---------|-------|
| **Python** | 3.8+ | Langage principal |
| **OpenAI Whisper** | Latest | Modèle de transcription |
| **PyAudio** | Latest | Capture audio en temps réel |
| **ThreadPoolExecutor** | Built-in | Traitement parallèle |
| **Threading** | Built-in | Enregistrement continu |
| **Queue** | Built-in | Buffer circulaire thread-safe |

### Bibliothèques standard utilisées
- `wave` : Manipulation de fichiers WAV
- `json` : Sérialisation/désérialisation des données
- `datetime` : Gestion des timestamps
- `ssl` : Configuration SSL (fix macOS)
- `os`, `sys` : Opérations système

### Architecture de traitement
```
┌─────────────────┐
│  Microphone     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Audio Recorder  │  (Thread continu)
│  Buffer Queue   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Segment Extract │  (10s toutes les 3s)
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│  ThreadPoolExecutor     │
│  ┌─────────┐ ┌────────┐│
│  │Worker 1 │ │Worker 2││  (Transcription parallèle)
│  └─────────┘ └────────┘│
└────────┬────────────────┘
         │
         ▼
┌─────────────────┐
│  JSON Saver     │  (Thread-safe)
└─────────────────┘
```

---

## 📁 Structure du projet

```
Whisper/
│
├── main.py                      # Script principal - transcription temps réel
│   ├── ContinuousAudioRecorder  # Classe d'enregistrement audio
│   └── ParallelTranscriptionClient  # Client de transcription parallèle
│
├── transcribe_file.py           # Transcription de fichiers audio
│   └── FileTranscriptionClient  # Client pour fichiers
│
├── list_sessions.py             # Utilitaire de visualisation des sessions
│
├── requirements.txt             # Dépendances Python
│
├── transcription/               # Dossier de sortie (généré automatiquement)
│   ├── session_*.json           # Sessions de transcription temps réel
│   ├── *.json                   # Transcriptions de fichiers (JSON)
│   ├── *.txt                    # Transcriptions de fichiers (TXT)
│   └── segment_*.wav            # Fichiers temporaires (auto-nettoyés)
│
└── README.md                    # Documentation (ce fichier)
```

### Description des modules

#### `main.py` (408 lignes)
Composants principaux :
- **ContinuousAudioRecorder** (lignes 24-135)
  - Enregistrement audio continu avec buffer circulaire
  - Extraction de segments audio de durée configurable
  - Gestion thread-safe du buffer audio

- **ParallelTranscriptionClient** (lignes 137-319)
  - Chargement et utilisation du modèle Whisper
  - Transcription asynchrone avec ThreadPoolExecutor
  - Sauvegarde JSON thread-safe
  - Finalisation propre des sessions

#### `transcribe_file.py` (150 lignes)
- **FileTranscriptionClient** (lignes 17-102)
  - Transcription synchrone de fichiers audio
  - Génération de timestamps par segment
  - Export double format (JSON + TXT)

#### `list_sessions.py` (48 lignes)
- Utilitaire CLI simple pour visualiser l'historique

---

## 🏗️ Architecture

### Enregistrement audio continu

Le système utilise un **buffer circulaire** implémenté avec `queue.Queue()` pour stocker les frames audio en continu :

```python
# Configuration optimale
chunk_size = 2048        # Chunks plus gros pour réduire les pertes
sample_rate = 44100      # Qualité CD pour meilleure précision
channels = 1             # Mono (suffisant pour la voix)
overlap_duration = 2     # Chevauchement entre segments
```

**Avantages :**
- Aucune perte de données audio
- Latence minimale (< 100ms)
- Thread-safe par design

### Traitement parallèle

Utilisation de `ThreadPoolExecutor` avec 2 workers :

```python
# Lancement asynchrone
future = executor.submit(transcribe_function, audio_file)

# Vérification non-bloquante
if future.done():
    result = future.result()
```

**Performance :**
- Segments de 10s transcris en ~5-8s (modèle large)
- Traitement simultané de 2 segments
- Débit effectif : ~1 segment/3s

### Sauvegarde JSON thread-safe

Utilisation de `threading.Lock()` pour éviter les corruptions :

```python
with self.json_lock:
    data = json.load(f)
    data["transcriptions"].append(entry)
    json.dump(data, f)
```

---

## ⚙️ Configuration avancée

### Modifier le modèle Whisper

Dans `main.py` (ligne 344) ou `transcribe_file.py` (ligne 117) :

```python
# Options disponibles
transcription_client = ParallelTranscriptionClient(
    model="tiny",    # Rapide, moins précis
    model="base",    # Équilibré
    model="small",   # Bon compromis
    model="medium",  # Haute qualité
    model="large",   # Qualité maximale (défaut)
    lang="fr"        # Langue (fr, en, es, de, etc.)
)
```

### Ajuster le nombre de workers

Dans `main.py` (ligne 344) :

```python
transcription_client = ParallelTranscriptionClient(
    model="large",
    lang="fr",
    max_workers=4  # Augmenter pour plus de parallélisme
)
```

⚠️ **Attention :** Plus de workers = plus de RAM utilisée

### Modifier les paramètres audio

Dans `main.py` (ligne 27) :

```python
audio_recorder = ContinuousAudioRecorder(
    chunk_size=4096,      # Chunks plus gros = moins de CPU
    sample_rate=48000,    # Qualité studio
    channels=2,           # Stéréo
    overlap_duration=3    # Plus de contexte entre segments
)
```

### Changer l'intervalle de segmentation

Dans `main.py` (ligne 382) :

```python
time.sleep(3)  # Modifier cette valeur (secondes)
```

---

## 🤝 Contribution

Les contributions sont les bienvenues ! Voici comment participer :

### 1. Fork le projet
```bash
git clone https://github.com/votre-username/Whisper.git
```

### 2. Créer une branche
```bash
git checkout -b feature/amelioration-xyz
```

### 3. Commit vos changements
```bash
git commit -m "feat: ajout de la fonctionnalité XYZ"
```

### 4. Push vers la branche
```bash
git push origin feature/amelioration-xyz
```

### 5. Ouvrir une Pull Request

### Conventions de code
- Suivre PEP 8 pour le style Python
- Documenter les fonctions avec docstrings
- Ajouter des tests unitaires si possible
- Utiliser des noms de variables explicites

### Idées de contribution
- [ ] Support GPU avec CUDA
- [ ] Interface web avec Flask/FastAPI
- [ ] Export dans d'autres formats (SRT, VTT pour sous-titres)
- [ ] Détection automatique de la langue
- [ ] Amélioration de la qualité audio (noise reduction)
- [ ] Dashboard de visualisation des sessions
- [ ] API REST pour intégration externe

---

## 📄 Licence

Ce projet est sous licence **MIT**.

```
MIT License

Copyright (c) 2025 Whisper Real-Time Transcription

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 📞 Support et contact

### Problèmes courants

**Erreur PyAudio :**
```bash
# Ubuntu/Debian
sudo apt-get install portaudio19-dev python3-pyaudio

# macOS
brew install portaudio
```

**Modèle Whisper non trouvé :**
```bash
# Téléchargement manuel
python -c "import whisper; whisper.load_model('large')"
```

**Microphone non détecté :**
```python
# Lister les périphériques audio disponibles
import pyaudio
p = pyaudio.PyAudio()
for i in range(p.get_device_count()):
    print(p.get_device_info_by_index(i))
```

### Rapporter un bug

Ouvrez une issue sur GitHub avec :
- Description détaillée du problème
- Logs complets d'erreur
- Système d'exploitation et version Python
- Étapes pour reproduire le bug

---

## 🎯 Roadmap

- [x] Transcription en temps réel
- [x] Traitement parallèle
- [x] Support multi-fichiers
- [ ] Interface graphique (GUI)
- [ ] Support GPU CUDA
- [ ] API REST
- [ ] Export SRT/VTT
- [ ] Dashboard web
- [ ] Docker containerization
- [ ] Tests unitaires complets

---

## 🙏 Remerciements

- **OpenAI** pour le modèle Whisper open-source
- **PyAudio** pour la capture audio simplifiée
- La communauté Python pour les excellentes bibliothèques

---

**Développé avec ❤️ pour la transcription audio haute performance**
