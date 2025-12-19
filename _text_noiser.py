import random
from typing import Tuple, Dict, Any
import jamo
import unicodedata


class TextNoiser:
    """Abstract base class for applying noise to text."""
    
    def apply_noise(self, sentence: str, char_index: int, noise_type: str) -> str:
        """Apply noise to a specific position in the sentence."""
        raise NotImplementedError("Subclasses must implement apply_noise method")
    
    def get_supported_noise_types(self) -> list:
        """Return list of supported noise types."""
        raise NotImplementedError("Subclasses must implement get_supported_noise_types method")


class KoreanTextNoiser(TextNoiser):
    """Applies noise to Korean text by decomposing to jamo, modifying, and recomposing."""
    CHOSUNG = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
    JUNGSUNG = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
    JONGSUNG = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
    ALL_JAMO = CHOSUNG + JUNGSUNG + JONGSUNG[1:]

    NOISE_TYPES = ["substitute", "swap", "delete", "insert", "spacing"]

    def get_supported_noise_types(self) -> list:
        """Return list of supported noise types."""
        return ["substitute", "swap", "delete", "insert", "spacing"]

    def _decompose_str(self, text: str) -> str:
        """Convert Korean text to jamo sequence."""
        return jamo.j2hcj(jamo.h2j(text))

    def _compose_str(self, jamo_str: str) -> str:
        """Compose jamo string into Korean syllables, preserving spaces as segment boundaries."""
        CHO_COMP  = self.CHOSUNG
        JUNG_COMP = self.JUNGSUNG
        JONG_COMP = self.JONGSUNG

        CHO_CANON  = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
        JUNG_CANON = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
        JONG_CANON = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

        CHO_INDEX  = {ch: i for i, ch in enumerate(CHO_COMP)}
        CHO_INDEX.update({ch: i for i, ch in enumerate(CHO_CANON)})

        JUNG_INDEX = {ch: i for i, ch in enumerate(JUNG_COMP)}
        JUNG_INDEX.update({ch: i for i, ch in enumerate(JUNG_CANON)})

        JONG_INDEX = {ch: i for i, ch in enumerate(JONG_COMP)}
        for i, ch in enumerate(JONG_CANON):
            if ch:
                JONG_INDEX[ch] = i

        HANGUL_BASE = 0xAC00

        def flush_segment(seg_chars: list[str]) -> str:
            if not seg_chars:
                return ""
            i, n = 0, len(seg_chars)
            out_seg: list[str] = []
            while i < n:
                ch = seg_chars[i]

                if (ch in CHO_INDEX) and (i + 1 < n) and (seg_chars[i + 1] in JUNG_INDEX):
                    ci = CHO_INDEX[seg_chars[i]]
                    ji = JUNG_INDEX[seg_chars[i + 1]]
                    i += 2

                    jong_i = 0
                    if (i < n) and (seg_chars[i] in JONG_INDEX):
                        if not (i + 1 < n and (seg_chars[i + 1] in JUNG_INDEX)):
                            jong_i = JONG_INDEX[seg_chars[i]]
                            i += 1

                    codepoint = HANGUL_BASE + (ci * 21 + ji) * 28 + jong_i
                    out_seg.append(chr(codepoint))
                else:
                    out_seg.append(ch)
                    i += 1
            return "".join(out_seg)

        out: list[str] = []
        seg: list[str] = []
        for ch in jamo_str:
            if ch == " ":
                out.append(flush_segment(seg))
                out.append(" ")
                seg = []
            else:
                seg.append(ch)
        out.append(flush_segment(seg))

        return unicodedata.normalize("NFC", "".join(out))

    def _apply_noise_to_jamo(self, jamo_list: list, noise_type: str) -> list:
        """Apply noise operation to jamo list."""
        if not jamo_list: return jamo_list
        n = len(jamo_list)
        if noise_type == "substitute":
            idx = random.randrange(n)
            jamo_list[idx] = random.choice(self.ALL_JAMO)
        elif noise_type == "swap":
            if n > 1:
                idx1, idx2 = random.sample(range(n), 2)
                jamo_list[idx1], jamo_list[idx2] = jamo_list[idx2], jamo_list[idx1]
        elif noise_type == "delete":
            idx = random.randrange(n)
            del jamo_list[idx]
        elif noise_type == "insert":
            idx = random.randrange(n)
            jamo_list.insert(random.randint(0, n), jamo_list[idx])
        elif noise_type == "spacing":
            pos = random.randint(0, n)
            jamo_list.insert(pos, ' ')
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")
        return jamo_list

    def apply_noise(self, sentence: str, char_index: int, noise_type: str) -> str:
        """Apply noise to Korean character at specified index."""
        if not (0 <= char_index < len(sentence)):
            return sentence
        target_char = sentence[char_index]
        if not ('가' <= target_char <= '힣'):
            return sentence

        L = char_index
        while L - 1 >= 0 and ('가' <= sentence[L - 1] <= '힣'):
            L -= 1
        R = char_index
        while R + 1 < len(sentence) and ('가' <= sentence[R + 1] <= '힣'):
            R += 1

        left_chunk   = sentence[L:char_index]
        target_chunk = sentence[char_index]
        right_chunk  = sentence[char_index + 1:R + 1]

        decomposed_left   = self._decompose_str(left_chunk)   if left_chunk   else ""
        decomposed_target = self._decompose_str(target_chunk)
        decomposed_right  = self._decompose_str(right_chunk)  if right_chunk  else ""

        jamo_list = list(decomposed_target)
        jamo_list = self._apply_noise_to_jamo(jamo_list, noise_type)

        recomposed_window = self._compose_str(decomposed_left + ''.join(jamo_list) + decomposed_right)

        out = sentence[:L] + recomposed_window + sentence[R + 1:]
        return unicodedata.normalize("NFC", out)


def randomly_replace_letter_with_report(noiser: TextNoiser, word: str) -> Tuple[str, Dict[str, Any]]:
    """Apply random noise to a word and return modified word with report."""
    if len(word) == 0:
        return word, {"category": "noop"}
    
    has_hangul = any('가' <= c <= '힣' for c in word)
    if not has_hangul:
        if random.random() <= 1.0 / (len(word) + 1):
            return word + ' ', {"category": "append_space"}
        else:
            return word, {"category": "noop"}
    
    hangul_positions = [i for i, c in enumerate(word) if '가' <= c <= '힣']
    if not hangul_positions:
        return word, {"category": "noop"}
    
    pos = random.choice(hangul_positions)
    noise_type = random.choice(noiser.NOISE_TYPES)
    
    try:
        modified_word = noiser.apply_noise(word, pos, noise_type)
        if modified_word != word:
            return modified_word, {
                "category": "korean_jamo_noise",
                "char_pos": pos,
                "noise_type": noise_type,
                "orig_char": word[pos],
            }
        else:
            return word, {"category": "noop"}
    except Exception:
        return word, {"category": "noop"}
