# Hindi Consonants (36 characters)
HINDI_CONSONANTS = [
    'क', 'ख', 'ग', 'घ', 'ङ',  # क-वर्ग (Ka varga)
    'च', 'छ', 'ज', 'झ', 'ञ',  # च-वर्ग (Cha varga)
    'ट', 'ठ', 'ड', 'ढ', 'ण',  # ट-वर्ग (Ta varga)
    'त', 'थ', 'द', 'ध', 'न',  # त-वर्ग (Ta varga)
    'प', 'फ', 'ब', 'भ', 'म',  # प-वर्ग (Pa varga)
    'य', 'र', 'ल', 'व',        # अंतःस्थ (Antastha)
    'श', 'ष', 'स', 'ह',        # ऊष्म (Ushma)
    'क्ष', 'त्र', 'ज्ञ'          # संयुक्त (Samyukta)
]

# Character to Index mapping
CHAR_TO_IDX = {char: idx for idx, char in enumerate(HINDI_CONSONANTS)}
IDX_TO_CHAR = {idx: char for char, idx in CHAR_TO_IDX.items()}

# English transliterations for UI
CHAR_TRANSLITERATION = {
    'क': 'ka', 'ख': 'kha', 'ग': 'ga', 'घ': 'gha', 'ङ': 'nga',
    'च': 'cha', 'छ': 'chha', 'ज': 'ja', 'झ': 'jha', 'ञ': 'nya',
    'ट': 'ta', 'ठ': 'tha', 'ड': 'da', 'ढ': 'dha', 'ण': 'na',
    'त': 'ta', 'थ': 'tha', 'द': 'da', 'ध': 'dha', 'न': 'na',
    'प': 'pa', 'फ': 'pha', 'ब': 'ba', 'भ': 'bha', 'म': 'ma',
    'य': 'ya', 'र': 'ra', 'ल': 'la', 'व': 'va',
    'श': 'sha', 'ष': 'sha', 'स': 'sa', 'ह': 'ha',
    'क्ष': 'ksha', 'त्र': 'tra', 'ज्ञ': 'gya'
}

NUM_CLASSES = len(HINDI_CONSONANTS)