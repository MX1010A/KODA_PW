# KODA_PW

Implementacja kodowania i dekodowania danych z wykorzystaniem algorytmu ANS (Asymmetric Numeral Systems).

## Wymagania

- Python 3
- NumPy
- Pillow

Instalacja zależności:

```bash
python -m pip install -r requirements.txt
```

## Koder
Informacje o argumentach skryptu:

```bash
./src/koder.py --help
```

np.:

```bash
./src/koder.py -cio /dev/null ./obrazy_testowe/chronometer.pgm
```

## ANS Decoder

Skrypt `ansdecoder.py` odpowiada za dekodowanie wcześniej zakodowanych danych.

Uruchomienie:

```powershell
python src/ansdecoder.py
```

### Argumenty

| Argument | Opis | Wartość domyślna |
|---|---|---|
| `-i`, `--input-folder` | Katalog z zakodowanymi plikami | `output-encoded` |
| `-o`, `--output-folder` | Katalog na zdekodowane pliki | `output-decoded` |
| `--cdf` | Ścieżka do pliku CDF | `cdf.txt` |
| `--range-bits` | Liczba bitów zakresu | `32` |
| `--renorm-bits` | Liczba bitów renormalizacji | `16` |
| `--original-folder` | Katalog z oryginalnymi plikami do weryfikacji | `obrazy_testowe` |
| `--check` | Porównanie zdekodowanych danych z oryginałami | `True` |
