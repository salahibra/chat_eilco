# Documentation convert_word_to_pdf.py - Guide Complet

## Vue d'ensemble

Le fichier `convert_word_to_pdf.py` est un **script utilitaire** qui convertit les documents Word (.docx) en PDF en utilisant LibreOffice. Il traite tous les fichiers du répertoire source et génère les fichiers PDF correspondants dans le répertoire destination.

---

## Utilité

**Objectif principal** : Préparer les documents pour l'ingestion dans la base de connaissances vectorielle

**Flux de travail**
```
1. Placer fichiers .docx dans ./backend/data/docx_files/
2. Exécuter convert_word_to_pdf.py
3. Fichiers PDF générés dans ./backend/data/pdf_files/
4. Knowledge_base charge les PDFs (pas les DOCX)
```

---

## Dépendances

### Packages Python

```python
import os           # Opérations fichiers/répertoires
import subprocess   # Exécution commandes shell
from pathlib import Path  # Gestion chemins
```

### Dépendances système

**LibreOffice** : Obligatoire pour conversion

```bash
# Installation Ubuntu/Debian
sudo apt-get install libreoffice

# Installation macOS
brew install libreoffice

# Installation Windows
# Télécharger depuis https://www.libreoffice.org/download/
```

**Vérification installation**
```bash
libreoffice --version
# LibreOffice 7.x.x
```

---

## Architecture

### Fonction principale

#### `convert_word_to_pdf(input_path, output_path) -> None`

Convertit un fichier Word en PDF en utilisant LibreOffice.

#### Signature
```python
def convert_word_to_pdf(input_path, output_path):
    subprocess.run(
        ['libreoffice', '--headless', '--convert-to', 'pdf', 
         input_path, '--outdir', os.path.dirname(output_path)],
        check=True
    )
```

#### Paramètres

| Paramètre | Type | Description |
|-----------|------|-------------|
| `input_path` | str | Chemin complet vers le fichier .docx |
| `output_path` | str | Chemin complet du fichier PDF (extension) |

#### Commande LibreOffice

```bash
libreoffice --headless --convert-to pdf <input_file> --outdir <output_dir>
```

**Options utilisées**

| Option | Description |
|--------|-------------|
| `--headless` | Mode sans interface graphique (serveur) |
| `--convert-to pdf` | Convertir au format PDF |
| `--outdir` | Répertoire de sortie |
| `check=True` | Lever exception si conversion échoue |

#### Exemple d'utilisation

```python
from convert_word_to_pdf import convert_word_to_pdf

# Conversion simple
convert_word_to_pdf(
    input_path="/path/to/document.docx",
    output_path="/path/to/document.pdf"
)
# LibreOffice convertit document.docx
# Génère document.pdf dans le répertoire spécifié
```

#### Gestion d'erreurs

```python
try:
    convert_word_to_pdf(input_path, output_path)
except subprocess.CalledProcessError as e:
    print(f"Conversion failed: {e}")
```

**Erreurs possibles**
- Fichier DOCX inexistant
- LibreOffice non installé
- Permissions d'écriture insuffisantes
- Format DOCX invalide

---

## Gestion des chemins

### Calcul des répertoires

```python
# Chemins absolus basés sur la localisation du script
script_dir = Path(__file__).resolve().parent
# /home/salah/rag/chat_eilco/backend/src

backend_dir = script_dir.parent
# /home/salah/rag/chat_eilco/backend

docx_dir = backend_dir / "data" / "docx_files"
# /home/salah/rag/chat_eilco/backend/data/docx_files

pdf_dir = backend_dir / "data" / "pdf_files"
# /home/salah/rag/chat_eilco/backend/data/pdf_files
```

### Avantages des chemins relatifs

✅ Script fonctionne peu importe où il est exécuté
✅ Chemins basés sur localisation du script, pas cwd
✅ Portable sur différentes machines

```bash
# Depuis n'importe quel répertoire
cd /tmp
python /home/salah/rag/chat_eilco/backend/src/convert_word_to_pdf.py
# → Chemin résolus correctement

cd /home/salah
python rag/chat_eilco/backend/src/convert_word_to_pdf.py
# → Chemin résolus correctement
```

---

## Boucle de traitement

### Code principal

```python
for filename in os.listdir(docx_dir):
    if filename.endswith('.docx'):
        input_file = str(docx_dir / filename)
        output_file = str(pdf_dir / filename.replace('.docx', '.pdf'))
        convert_word_to_pdf(input_file, output_file)
        print(f'Converted {input_file} to {output_file}')
```

### Processus étape par étape

1. **Énumération fichiers**
   ```python
   for filename in os.listdir(docx_dir):
   ```
   Liste tous les fichiers dans `./backend/data/docx_files/`

2. **Filtrage .docx**
   ```python
   if filename.endswith('.docx'):
   ```
   Traite uniquement les fichiers `.docx`
   Ignore autres extensions

3. **Construction chemins**
   ```python
   input_file = str(docx_dir / filename)
   # /home/.../backend/data/docx_files/document.docx
   
   output_file = str(pdf_dir / filename.replace('.docx', '.pdf'))
   # /home/.../backend/data/pdf_files/document.pdf
   ```

4. **Conversion**
   ```python
   convert_word_to_pdf(input_file, output_file)
   ```

5. **Log**
   ```python
   print(f'Converted {input_file} to {output_file}')
   ```

### Exemple d'exécution

**Fichiers source**
```
./backend/data/docx_files/
├── presentation.docx
├── regulations.docx
├── course_outline.docx
└── README.txt (ignoré)
```

**Exécution**
```bash
python convert_word_to_pdf.py
```

**Sortie console**
```
Converted /home/.../docx_files/presentation.docx to /home/.../pdf_files/presentation.pdf
Converted /home/.../docx_files/regulations.docx to /home/.../pdf_files/regulations.pdf
Converted /home/.../docx_files/course_outline.docx to /home/.../pdf_files/course_outline.pdf
```

**Fichiers générés**
```
./backend/data/pdf_files/
├── presentation.pdf
├── regulations.pdf
└── course_outline.pdf
```

---

## Cas d'usage

### Cas 1 : Conversion batch initiale

Convertir tous les documents DOCX de l'établissement.

```bash
# 1. Placer tous les DOCX
cp /path/to/documents/*.docx ./backend/data/docx_files/

# 2. Exécuter conversion
python backend/src/convert_word_to_pdf.py

# 3. Résultat
# ./backend/data/pdf_files/ contient tous les PDFs
```

### Cas 2 : Ajout de nouveaux documents

Ajouter progressivement de nouveaux documents.

```bash
# 1. Placer nouveau DOCX
cp new_document.docx ./backend/data/docx_files/

# 2. Exécuter conversion
python backend/src/convert_word_to_pdf.py
# → Convertit tous les DOCX (duplicates pas gérés)

# 3. Ajouter à la base de connaissances
# - Supprimer vectorstore ancien
# - Relancer API (Knowledge_base recréé)
```

### Cas 3 : Préparation avant ingestion

Avant de créer la base de connaissances vectorielle.

```bash
# Workflow complet
1. Placer DOCX dans docx_files/
2. python convert_word_to_pdf.py
3. python api.py
   → Knowledge_base charge PDFs
   → Vectorstore créé
```

---

## Structure répertoires

### État initial

```
./backend/
├── data/
│   ├── docx_files/          # Source (documents Word)
│   │   ├── file1.docx
│   │   ├── file2.docx
│   │   └── ...
│   ├── pdf_files/           # Destination (résultat conversion)
│   │   └── (vide initialement)
│   └── vectorstore/         # FAISS index (créé par Knowledge_base)
├── src/
│   ├── convert_word_to_pdf.py  # Ce script
│   ├── api.py
│   ├── Knowledge_base.py
│   └── ...
└── docker-compose.yml
```

### État après conversion

```
./backend/
├── data/
│   ├── docx_files/
│   │   ├── file1.docx
│   │   └── file2.docx
│   ├── pdf_files/
│   │   ├── file1.pdf        # ← Généré
│   │   └── file2.pdf        # ← Généré
│   └── vectorstore/
│       └── (vide)
└── ...
```

---

## Performance

### Temps de conversion

**Par fichier**
- Petit document (~10 pages) : 1-2 secondes
- Document moyen (~50 pages) : 3-5 secondes
- Gros document (~200+ pages) : 10-20 secondes

**Batch (multiple fichiers)**
- 10 documents : ~30-60 secondes
- 50 documents : 3-10 minutes
- 100+ documents : 10-30 minutes

**Facteurs**
- Taille du document
- Complexité mise en forme
- Performance système
- Charge CPU

### Optimisation

```python
# Mode parallèle (avancé)
from multiprocessing import Pool

def convert_wrapper(args):
    convert_word_to_pdf(*args)

# Traitement 4 fichiers en parallèle
with Pool(4) as pool:
    pool.map(convert_wrapper, [
        (input1, output1),
        (input2, output2),
        (input3, output3),
        (input4, output4)
    ])
```

---

## Gestion d'erreurs

### Erreur : LibreOffice non trouvé

```
FileNotFoundError: [Errno 2] No such file or directory: 'libreoffice'
```

**Solution**
```bash
# Installer LibreOffice
sudo apt-get install libreoffice  # Linux
brew install libreoffice           # macOS
```

### Erreur : Fichier DOCX invalide

```
CalledProcessError: Command returned non-zero exit status 1
```

**Causes**
- Fichier corrompu
- Format DOCX invalide
- Permissions insuffisantes

**Solutions**
```python
# Vérifier existence fichier
if not os.path.exists(input_path):
    print(f"File not found: {input_path}")
    return

# Vérifier extension
if not input_path.endswith('.docx'):
    print(f"Invalid extension: {input_path}")
    return

# Vérifier permissions
if not os.access(input_path, os.R_OK):
    print(f"No read permission: {input_path}")
    return
```

### Erreur : Répertoire de sortie inexistant

```
CalledProcessError: Error
```

**Solution**
```python
import os

# Créer répertoire s'il n'existe pas
os.makedirs(os.path.dirname(output_path), exist_ok=True)

convert_word_to_pdf(input_path, output_path)
```

---

## Amélioration robuste

### Version avec gestion d'erreurs

```python
import os
import subprocess
from pathlib import Path

def convert_word_to_pdf_safe(input_path, output_path):
    """Convert with comprehensive error handling"""
    
    # Vérifications préalables
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    if not input_path.endswith('.docx'):
        raise ValueError(f"Invalid file format: {input_path}")
    
    # Créer répertoire de sortie
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    try:
        subprocess.run(
            ['libreoffice', '--headless', '--convert-to', 'pdf',
             input_path, '--outdir', os.path.dirname(output_path)],
            check=True,
            capture_output=True,
            timeout=120
        )
        return True
    except subprocess.TimeoutExpired:
        print(f"Timeout: Conversion took too long for {input_path}")
        return False
    except subprocess.CalledProcessError as e:
        print(f"Conversion error for {input_path}: {e.stderr}")
        return False
    except Exception as e:
        print(f"Unexpected error: {e}")
        return False

# Utilisation
script_dir = Path(__file__).resolve().parent
backend_dir = script_dir.parent
docx_dir = backend_dir / "data" / "docx_files"
pdf_dir = backend_dir / "data" / "pdf_files"

for filename in os.listdir(docx_dir):
    if filename.endswith('.docx'):
        input_file = str(docx_dir / filename)
        output_file = str(pdf_dir / filename.replace('.docx', '.pdf'))
        
        if convert_word_to_pdf_safe(input_file, output_file):
            print(f'✓ Converted {filename}')
        else:
            print(f'✗ Failed to convert {filename}')
```

---

## Intégration avec le système

### Flux dans Knowledge_base

```
1. convert_word_to_pdf.py
   └─ Génère ./backend/data/pdf_files/*.pdf
   
2. Knowledge_base.__init__()
   └─ Charge PDFs depuis ./backend/data/pdf_files/
   
3. DoclingLoader
   └─ Traite les PDFs
   
4. FAISS vectorstore
   └─ Indexe les chunks
```

### Automatisation (optionnel)

**Docker Compose**
```yaml
services:
  convert:
    image: python:3.10
    volumes:
      - ./backend:/app
    working_dir: /app/src
    command: python convert_word_to_pdf.py
    depends_on: []
```

---

## Alternatives de conversion

### Option 1 : LibreOffice (utilisée actuellement)

✅ Préservation parfaite mise en forme
✅ OCR automatique (documents scannés)
✅ Gratuit et open-source
❌ Dépendance système

### Option 2 : python-docx + reportlab

```python
from docx import Document
from reportlab.pdfgen import canvas

# Conversion document par document
# Plus léger mais moins de mise en forme
```

### Option 3 : pandoc

```bash
pandoc input.docx -o output.pdf
```

### Option 4 : Services cloud

```
- CloudConvert API
- Zamzar API
- Online converters

❌ Coûteux
❌ Dépendance réseau
✅ Pas d'installation locale
```

---

## Bonnes pratiques

### 1. Valider avant conversion

```python
# Vérifier DOCX valide
import zipfile

def is_valid_docx(filepath):
    try:
        with zipfile.ZipFile(filepath) as z:
            return '[Content_Types].xml' in z.namelist()
    except:
        return False
```

### 2. Gérer les doublons

```python
# Éviter reconversion
existing_pdfs = set(os.listdir(pdf_dir))

for filename in os.listdir(docx_dir):
    if filename.endswith('.docx'):
        pdf_name = filename.replace('.docx', '.pdf')
        if pdf_name in existing_pdfs:
            print(f'Skipping {filename} (already converted)')
            continue
        
        # Convertir
```

### 3. Logger les opérations

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('conversion.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Utilisation
logger.info(f'Converting {input_file}')
logger.error(f'Failed to convert {input_file}')
```

### 4. Rapport de conversion

```python
def convert_all_with_report():
    results = {
        'successful': [],
        'failed': [],
        'skipped': []
    }
    
    for filename in os.listdir(docx_dir):
        if filename.endswith('.docx'):
            try:
                # Conversion
                results['successful'].append(filename)
            except Exception as e:
                results['failed'].append((filename, str(e)))
    
    print(f"\n=== Conversion Report ===")
    print(f"✓ Successful: {len(results['successful'])}")
    print(f"✗ Failed: {len(results['failed'])}")
    
    for filename, error in results['failed']:
        print(f"  - {filename}: {error}")
```

---

## Exemples complets

### Exemple 1 : Utilisation basique

```python
from convert_word_to_pdf import convert_word_to_pdf

# Conversion simple
try:
    convert_word_to_pdf(
        input_path="/path/to/document.docx",
        output_path="/path/to/document.pdf"
    )
    print("✓ Conversion successful")
except Exception as e:
    print(f"✗ Conversion failed: {e}")
```

### Exemple 2 : Conversion batch avec filtre

```python
from convert_word_to_pdf import convert_word_to_pdf
import os
from pathlib import Path

script_dir = Path(__file__).resolve().parent
backend_dir = script_dir.parent
docx_dir = backend_dir / "data" / "docx_files"
pdf_dir = backend_dir / "data" / "pdf_files"

# Convertir avec préfixe spécifique
prefix = "master"  # Convertir seulement fichiers commençant par "master"

for filename in os.listdir(docx_dir):
    if filename.startswith(prefix) and filename.endswith('.docx'):
        input_file = str(docx_dir / filename)
        output_file = str(pdf_dir / filename.replace('.docx', '.pdf'))
        
        try:
            convert_word_to_pdf(input_file, output_file)
            print(f'✓ {filename}')
        except Exception as e:
            print(f'✗ {filename}: {e}')
```

### Exemple 3 : Conversion en arrière-plan (async)

```python
import subprocess
import os
from pathlib import Path
import time

script_dir = Path(__file__).resolve().parent
backend_dir = script_dir.parent
docx_dir = backend_dir / "data" / "docx_files"
pdf_dir = backend_dir / "data" / "pdf_files"

processes = []

# Lancer toutes conversions en parallèle
for filename in os.listdir(docx_dir):
    if filename.endswith('.docx'):
        input_file = str(docx_dir / filename)
        output_file = str(pdf_dir / filename.replace('.docx', '.pdf'))
        
        # Lancer en arrière-plan
        proc = subprocess.Popen([
            'libreoffice', '--headless', '--convert-to', 'pdf',
            input_file, '--outdir', str(pdf_dir)
        ])
        processes.append((filename, proc))
        print(f'Started conversion of {filename}')

# Attendre fin
for filename, proc in processes:
    proc.wait()
    print(f'Finished conversion of {filename}')
```

---

## Structure du fichier

```python
import os
import subprocess
from pathlib import Path

# 1. Définition fonction
def convert_word_to_pdf(input_path, output_path):
    subprocess.run([...], check=True)

# 2. Résolution chemins
script_dir = Path(__file__).resolve().parent
backend_dir = script_dir.parent
docx_dir = backend_dir / "data" / "docx_files"
pdf_dir = backend_dir / "data" / "pdf_files"

# 3. Boucle traitement
for filename in os.listdir(docx_dir):
    if filename.endswith('.docx'):
        # Conversion et log
```

---

## Résumé

| Aspect | Détail |
|--------|--------|
| **Objectif** | Convertir DOCX → PDF |
| **Dépendance système** | LibreOffice |
| **Entrée** | `./backend/data/docx_files/*.docx` |
| **Sortie** | `./backend/data/pdf_files/*.pdf` |
| **Chemins** | Relatifs au script |
| **Temps conversion** | 1-20 sec par document |
| **Erreurs** | Gérées par subprocess.CalledProcessError |
| **Logs** | Simple print() |
| **Usage** | `python convert_word_to_pdf.py` |

---

