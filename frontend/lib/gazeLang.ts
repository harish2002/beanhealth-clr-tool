/**
 * BeanHealth CLR — camera guidance in Tamil and Hindi
 * ====================================================
 *
 * What the nine-gaze camera tells the patient (prompt per position) and the
 * operator (what the frame still lacks), in English, Tamil or Hindi, shown on
 * screen and spoken. Tamil and Hindi speak to the patient directly ("your
 * right"); "right" and "left" are always the patient's own.
 *
 * The translations are ours and await review by native speakers.
 */
import { promptFor, type Check } from "./gazeCapture.ts";
import type { NineGazePosition } from "./types.ts";

export type GuideLang = "en" | "ta" | "hi";
export const GUIDE_LANGS: GuideLang[] = ["en", "ta", "hi"];
export const LANG_LABEL: Record<GuideLang, string> = { en: "English", ta: "தமிழ் (Tamil)", hi: "हिन्दी (Hindi)" };
/** BCP 47 tag for speech synthesis. */
export const SPEECH_LANG: Record<GuideLang, string> = { en: "en-IN", ta: "ta-IN", hi: "hi-IN" };

type Local = Exclude<GuideLang, "en">;
type Text = { title: string; sub: string };

const DIR: Record<Local, Partial<Record<NineGazePosition, string>>> = {
  ta: {
    right: "உங்கள் வலது பக்கம்", left: "உங்கள் இடது பக்கம்", up: "மேலே", down: "கீழே",
    up_right: "மேலே, உங்கள் வலது பக்கம்", up_left: "மேலே, உங்கள் இடது பக்கம்",
    down_right: "கீழே, உங்கள் வலது பக்கம்", down_left: "கீழே, உங்கள் இடது பக்கம்",
  },
  hi: {
    right: "अपनी दाईं ओर", left: "अपनी बाईं ओर", up: "ऊपर", down: "नीचे",
    up_right: "ऊपर, अपनी दाईं ओर", up_left: "ऊपर, अपनी बाईं ओर",
    down_right: "नीचे, अपनी दाईं ओर", down_left: "नीचे, अपनी बाईं ओर",
  },
};

const PROMPT: Record<Local, Partial<Record<NineGazePosition, Text>> & { gaze: (dir: string) => Text }> = {
  ta: {
    primary: { title: "விளக்கை நேராகப் பாருங்கள்", sub: "தலை கேமராவை நோக்கி, தாடை நேராக" },
    tilt_right: { title: "தலையை வலது தோள் பக்கம் சாய்க்கவும்", sub: "கண்கள் விளக்கையே பார்க்கட்டும்" },
    tilt_left: { title: "தலையை இடது தோள் பக்கம் சாய்க்கவும்", sub: "கண்கள் விளக்கையே பார்க்கட்டும்" },
    head_posture: { title: "விளக்கைப் பாருங்கள்", sub: "தலையை வழக்கம் போல் வைத்திருங்கள் — இப்போது நேராக்க வேண்டாம்" },
    cover_L: { title: "இடது கண்ணைக் கையால் மறைக்கவும்", sub: "வலது கண் விளக்கைப் பார்க்கட்டும்" },
    cover_R: { title: "வலது கண்ணைக் கையால் மறைக்கவும்", sub: "இடது கண் விளக்கைப் பார்க்கட்டும்" },
    protrusion_view: { title: "தலையைப் பின்னால் சாய்க்கவும்", sub: "தாடை மேலே, கண்கள் விளக்கையே பார்க்கட்டும்" },
    head_turn_right: { title: "முகத்தை உங்கள் வலது பக்கம் திருப்புங்கள்", sub: "கண்கள் விளக்கையே பார்க்கட்டும்" },
    head_turn_left: { title: "முகத்தை உங்கள் இடது பக்கம் திருப்புங்கள்", sub: "கண்கள் விளக்கையே பார்க்கட்டும்" },
    head_turn_up: { title: "தாடையை மேலே உயர்த்துங்கள்", sub: "கண்கள் விளக்கையே பார்க்கட்டும்" },
    head_turn_down: { title: "தாடையைக் கீழே இறக்குங்கள்", sub: "கண்கள் விளக்கையே பார்க்கட்டும்" },
    lids_closed: { title: "இரண்டு கண்களையும் மெதுவாக மூடுங்கள்", sub: "தூங்குவது போல் — இறுக்கி மூட வேண்டாம். தலை கேமராவை நோக்கி" },
    gaze: (dir) => ({ title: `${dir} பாருங்கள்`, sub: "தலையை அசைக்காதீர்கள் — கண்களை மட்டும் நகர்த்துங்கள்" }),
  },
  hi: {
    primary: { title: "सीधे रोशनी की ओर देखिए", sub: "सिर कैमरे की ओर, ठोड़ी सीधी" },
    tilt_right: { title: "सिर को दाएँ कंधे की ओर झुकाइए", sub: "आँखें रोशनी पर ही रहें" },
    tilt_left: { title: "सिर को बाएँ कंधे की ओर झुकाइए", sub: "आँखें रोशनी पर ही रहें" },
    head_posture: { title: "रोशनी की ओर देखिए", sub: "सिर वैसे ही रखिए जैसे आमतौर पर रखते हैं — अभी सीधा मत कीजिए" },
    cover_L: { title: "बाईं आँख को हाथ से ढकिए", sub: "दाईं आँख रोशनी की ओर देखे" },
    cover_R: { title: "दाईं आँख को हाथ से ढकिए", sub: "बाईं आँख रोशनी की ओर देखे" },
    protrusion_view: { title: "सिर पीछे की ओर झुकाइए", sub: "ठोड़ी ऊपर, आँखें रोशनी पर ही रहें" },
    head_turn_right: { title: "चेहरा अपनी दाईं ओर घुमाइए", sub: "आँखें रोशनी पर ही रहें" },
    head_turn_left: { title: "चेहरा अपनी बाईं ओर घुमाइए", sub: "आँखें रोशनी पर ही रहें" },
    head_turn_up: { title: "ठोड़ी ऊपर उठाइए", sub: "आँखें रोशनी पर ही रहें" },
    head_turn_down: { title: "ठोड़ी नीचे कीजिए", sub: "आँखें रोशनी पर ही रहें" },
    lids_closed: { title: "दोनों आँखें धीरे से बंद कीजिए", sub: "जैसे सो रहे हों — ज़ोर से मत भींचिए। सिर कैमरे की ओर" },
    gaze: (dir) => ({ title: `${dir} देखिए`, sub: "सिर स्थिर रखिए — सिर्फ़ आँखें घुमाइए" }),
  },
};

const HINT: Record<Local, {
  face: string; size: string; facing: string; tilt: string; still: string; turn: string;
  gaze: (dir: string) => string; cover: string; reflex: string;
}> = {
  ta: {
    face: "கேமராவை முகத்தை நோக்கிப் பிடிக்கவும்",
    size: "ஃபோனைக் கண்களுக்கு அருகில் கொண்டு வரவும்",
    facing: "தலையைக் கேமராவை நோக்கி நேராக வைக்கவும்",
    tilt: "தலையைத் தோள் பக்கம் சாய்க்கவும் — திருப்ப வேண்டாம்",
    still: "தலையை அசைக்காதீர்கள் — கண்களை மட்டும் நகர்த்துங்கள்",
    turn: "தலையை இன்னும் கொஞ்சம் திருப்புங்கள் — கண்கள் விளக்கையே பார்க்கட்டும்",
    gaze: (dir) => `இன்னும் கொஞ்சம் ${dir} பாருங்கள்`,
    cover: "கண்ணை முழுமையாக மறைக்கவும் — கை அல்லது அட்டையால்",
    reflex: "கண்ணில் ஒளிப்புள்ளி இல்லை — டார்ச்சை ஆன் செய்து விளக்கைப் பாருங்கள்",
  },
  hi: {
    face: "कैमरा चेहरे की ओर कीजिए",
    size: "फ़ोन आँखों के पास लाइए",
    facing: "सिर कैमरे की ओर सीधा रखिए",
    tilt: "सिर कंधे की ओर झुकाइए — घुमाइए मत",
    still: "सिर स्थिर रखिए — सिर्फ़ आँखें घुमाइए",
    turn: "सिर थोड़ा और घुमाइए — आँखें रोशनी पर ही रहें",
    gaze: (dir) => `थोड़ा और ${dir} देखिए`,
    cover: "आँख को पूरी तरह ढकिए — हाथ या कार्ड से",
    reflex: "आँख में रोशनी का बिंदु नहीं दिखा — टॉर्च चालू कीजिए और रोशनी की ओर देखिए",
  },
};

const STATUS: Record<GuideLang, { hold: string; ready: string; done: string }> = {
  en: { hold: "Hold still…", ready: "Ready — press the shutter", done: "All photos taken. Review them, then use them." },
  ta: { hold: "அசையாமல் இருங்கள்…", ready: "தயார் — பட்டனை அழுத்தவும்", done: "எல்லாப் படங்களும் எடுக்கப்பட்டன. சரிபார்த்துப் பயன்படுத்தவும்." },
  hi: { hold: "स्थिर रहिए…", ready: "तैयार — बटन दबाइए", done: "सभी फ़ोटो ले ली गई हैं। जाँचकर इस्तेमाल कीजिए।" },
};

/** The instruction for a position in the chosen language. */
export function promptIn(position: NineGazePosition, lang: GuideLang): Text {
  if (lang === "en") return promptFor(position);
  const fixed = PROMPT[lang][position];
  if (fixed) return fixed;
  return PROMPT[lang].gaze(DIR[lang][position] ?? promptFor(position).title);
}

/** What a failing check asks for, in the chosen language (English keeps its detailed hint). */
export function hintIn(check: Check, position: NineGazePosition, lang: GuideLang): string | null {
  if (check.ok) return null;
  if (lang === "en") return check.hint;
  const h = HINT[lang];
  switch (check.id) {
    case "face": return h.face;
    case "size": return h.size;
    case "head":
      if (position.startsWith("tilt_")) return h.tilt;
      if (position.startsWith("head_turn_") || position === "protrusion_view") return h.turn;
      if (position === "primary" || position === "lids_closed" || position.startsWith("cover_")) return h.facing;
      return h.still;
    case "gaze": return h.gaze(DIR[lang][position] ?? "");
    case "cover": return h.cover;
    case "reflex": return h.reflex;
  }
}

export const statusIn = (lang: GuideLang) => STATUS[lang];
