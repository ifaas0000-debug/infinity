import os
import json
import random
import requests
import asyncio
import time
import base64
from datetime import datetime
import pytz
import yfinance as yf
import mplfinance as mpf
import pandas as pd
import edge_tts
from gtts import gTTS
from PIL import Image

if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.LANCZOS

from groq import Groq
from moviepy.editor import (
    VideoFileClip,
    ImageClip,
    AudioFileClip,
    CompositeAudioClip,
    TextClip,
    CompositeVideoClip,
    concatenate_videoclips,
)
from moviepy.audio.fx.all import audio_loop
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# 1. Check IST Time & Decide Mode (Paper Trade Chart vs Gyan Vardhak)
ist = pytz.timezone("Asia/Kolkata")
now_ist = datetime.now(ist)
is_weekday = now_ist.weekday() < 5
is_market_time = is_weekday and (9 <= now_ist.hour <= 15) and not (now_ist.hour == 9 and now_ist.minute < 30)

mode = "GYAN"
chart_info = {}

if is_market_time:
    try:
        df = yf.download("^NSEI", period="3d", interval="15m", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        last_candle_date = df.index[-1].tz_convert(ist).date()

        if last_candle_date == now_ist.date() and len(df) >= 15:
            # Calculate RSI-14 & EMA-9 for smarter trend filtering
            delta = df["Close"].diff()
            gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
            rs = gain / loss.replace(0, 1e-9)
            df["RSI"] = 100 - (100 / (1 + rs))

            recent = df.tail(22)
            spot = float(recent["Close"].iloc[-1])
            ema9 = float(recent["Close"].ewm(span=9).mean().iloc[-1])
            rsi_val = round(float(recent["RSI"].iloc[-1]), 1)
            high_lvl = float(recent["High"].tail(6).max())
            low_lvl = float(recent["Low"].tail(6).min())

            # Avoid dead sideways trap (RSI between 47 and 53)
            if 47.0 <= rsi_val <= 53.0:
                print(f"Sideways market detected (RSI={rsi_val}), switching to GYAN mode.")
                mode = "GYAN"
            else:
                mode = "PAPER_TRADE"
                if spot >= ema9 and rsi_val > 53.0:
                    bias = f"Bullish CE Study (RSI {rsi_val})"
                    entry_zone = round(spot, 1)
                    sl_lvl = round(low_lvl - 10, 1)
                    risk_pts = max(round(entry_zone - sl_lvl, 1), 20.0)
                    target_lvl = round(entry_zone + (risk_pts * 2), 1)
                else:
                    bias = f"Bearish PE Study (RSI {rsi_val})"
                    entry_zone = round(spot, 1)
                    sl_lvl = round(high_lvl + 10, 1)
                    risk_pts = max(round(sl_lvl - entry_zone, 1), 20.0)
                    target_lvl = round(entry_zone - (risk_pts * 2), 1)

                # Updated Nifty 50 Lot Size = 65 Qty within Rs 10,000 Virtual Budget
                lot_size = 65
                atm_premium = 125
                capital_used = lot_size * atm_premium
                max_risk_rs = 950

                mc = mpf.make_marketcolors(up="#00ff88", down="#ff4444", edge="inherit", wick="inherit", volume="in")
                s = mpf.make_mpf_style(marketcolors=mc, base_mpf_style="nightclouds", gridcolor="#222222")
                hlines = dict(hlines=[entry_zone, sl_lvl, target_lvl], colors=["#00bfff", "#ff3333", "#00ff88"], linestyle="--", linewidths=1.8)

                mpf.plot(
                    recent,
                    type="candle",
                    style=s,
                    hlines=hlines,
                    title=f"\nNIFTY 50 | Rs 10k Virtual Setup ({now_ist.strftime('%I:%M %p')})",
                    ylabel="Nifty Spot",
                    figsize=(6.5, 11.5),
                    savefig=dict(fname="chart.png", dpi=170, bbox_inches="tight", pad_inches=0.2),
                )
                chart_info = {
                    "spot": spot,
                    "rsi": rsi_val,
                    "bias": bias,
                    "entry": entry_zone,
                    "sl": sl_lvl,
                    "target": target_lvl,
                    "lot_size": lot_size,
                    "capital_used": capital_used,
                    "max_risk_rs": max_risk_rs,
                }
    except Exception as e:
        print("Market data check failed, switching to GYAN mode:", e)
        mode = "GYAN"

print("Running Mode:", mode)
# 2. Self-Learning Analytics Memory (Reads past YouTube views to improve hooks)
oauth_token_url = f"https://oauth2{'.'}googleapis{'.'}com/token"
creds = Credentials(
    token=None,
    refresh_token=os.environ["YT_REFRESH_TOKEN"],
    token_uri=oauth_token_url,
    client_id=os.environ["YT_CLIENT_ID"],
    client_secret=os.environ["YT_CLIENT_SECRET"],
)
youtube = build("youtube", "v3", credentials=creds)

MEMORY_FILE = "analytics_memory.json"
memory_data = []
if os.path.exists(MEMORY_FILE):
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            memory_data = json.load(f)
    except Exception:
        memory_data = []

past_ids = [item["id"] for item in memory_data[-15:] if item.get("id")]
if past_ids:
    try:
        stats_res = youtube.videos().list(part="statistics", id=",".join(past_ids)).execute()
        stats_map = {v["id"]: int(v["statistics"].get("viewCount", 0)) for v in stats_res.get("items", [])}
        for item in memory_data:
            if item.get("id") in stats_map:
                item["views"] = stats_map[item["id"]]
    except Exception as e:
        print("Analytics refresh skipped:", e)

sorted_vids = sorted(memory_data, key=lambda x: x.get("views", 0), reverse=True)
top_winners = [f"{v['title']} ({v.get('views', 0)} views)" for v in sorted_vids[:3]]
past_titles = [v["title"] for v in memory_data[-20:]]

learning_context = ""
if top_winners:
    learning_context = f"""
SELF-LEARNING CHANNEL INSIGHTS:
- Top Performing Past Titles: {top_winners}
- Already Covered Titles (DO NOT REPEAT): {past_titles}
- Follow the hook energy and structure of the Top Performing Titles while keeping content 100% fresh.
"""

# 3. Generate SEBI-Safe Educational Script via Groq
client = Groq(api_key=os.environ["GROQ_API_KEY"])

if mode == "PAPER_TRADE":
    prompt = f"""
You are a disciplined Indian Nifty 50 options educator. Explain a purely educational paper-trade chart study using a Rs 10,000 virtual capital rule in natural Hinglish (Hindi written in clean Roman Hinglish with English trading terms like Nifty, RSI, Stop-Loss, Target, Risk-Reward).

Live Chart Data:
- Nifty 50 Spot: {chart_info['spot']} (RSI-14: {chart_info['rsi']})
- Trend Bias: {chart_info['bias']}
- Reference Zone: {chart_info['entry']}
- Chart Stop-Loss Level: {chart_info['sl']}
- 1:2 Target Level: {chart_info['target']}
- Virtual Capital Rule: Out of Rs 10,000 budget, 1 Nifty Lot ({chart_info['lot_size']} qty) uses approx Rs {chart_info['capital_used']}, capping max risk under Rs {chart_info['max_risk_rs']}.
{learning_context}

Strict SEBI Compliance Rules:
- Frame it 100% as an educational paper-trade case study, NEVER give buy/sell calls or guarantee profits.
- Start with a sharp 3-second hook about managing Rs 10,000 capital on Nifty 50 today.
- Keep it crisp (38 seconds / ~90 words).
- End with: 'Yeh sirf educational paper trade study hai, real trade se pehle apni research zaroor karein.'

Output strictly in this format:
TITLE: <Catchy Educational Nifty Title under 85 chars with #Shorts>
KEYWORD: stock market chart
SCRIPT: <Only the spoken narration>
"""
else:
    GYAN_TOPICS = [
        "Option Buying mein Theta Decay (Time Value) premium ko kaise khata hai",
        "Rs 10,000 chhote capital aur 65 lot size ke saath Nifty Option Risk Management kaise karein",
        "Overtrading aur Revenge Trading se bachne ke 3 golden rules",
        "Nifty Option Chain mein Open Interest (OI) aur PCR ka asli matlab kya hota hai",
        "RSI aur EMA ka combination sideways market mein loss se kaise bachata hai",
        "Out of the Money (OTM) vs At the Money (ATM) options mein kya fark hai",
    ]
    topic = random.choice(GYAN_TOPICS)
    prompt = f"""
You are a practical Indian options trading mentor. Create a 38-second (~90 words) educational YouTube Short in natural Hinglish (Hindi in clean Roman script + English trading terms).

Topic: {topic}
{learning_context}

Rules:
- Start with a strong hook that stops traders from scrolling.
- Give practical, clear examples for Nifty 50 option buyers (lot size 65).
- Do NOT promise profits or give tips.
- End with a question to boost comments.

Output strictly in this format:
TITLE: <Catchy Option Trading Learning Title under 85 chars with #Shorts>
KEYWORD: <2-word English finance term e.g. stock trading>
SCRIPT: <Only the spoken narration>
"""

CANDIDATE_MODELS = [
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]

res = None
for m in CANDIDATE_MODELS:
    try:
        chat = client.chat.completions.create(
            model=m,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        res = chat.choices[0].message.content.strip()
        break
    except Exception:
        pass

if not res:
    models = [m.id for m in client.models.list().data if "whisper" not in m.id and "guard" not in m.id and "tts" not in m.id]
    res = client.chat.completions.create(model=models[0], messages=[{"role": "user", "content": prompt}]).choices[0].message.content.strip()

title = "Nifty 50 Option Trading Lesson #Shorts"
keyword = "stock market"
script_lines = []

for line in res.split("\n"):
    line = line.strip()
    if line.startswith("TITLE:"):
        title = line.replace("TITLE:", "").strip()[:95]
    elif line.startswith("KEYWORD:"):
        keyword = line.replace("KEYWORD:", "").strip()
    elif line.startswith("SCRIPT:"):
        script_lines.append(line.replace("SCRIPT:", "").strip())
    elif line and not line.startswith(("TITLE:", "KEYWORD:")):
        script_lines.append(line)

script = " ".join(script_lines).strip()
import re
# Clean any accidental prompt labels like "3-second hook:" or "**" from voiceover/subtitles
script = re.sub(r"(?i)(3-second hook|hook|script|intro|outro)\s*:\s*", "", script)
script = script.replace("*", "").replace('"', "").strip()

# Cap script at max 85 words so video NEVER crosses 55 seconds (stays 100% YouTube Short)
words_limit = script.split()
if len(words_limit) > 85:
    script = " ".join(words_limit[:85]).strip()
print("Title:", title)

# 4. Generate Voiceover (3 Retries on Edge-TTS + gTTS Backup) + Background Music
async def make_audio():
    communicate = edge_tts.Communicate(script, "hi-IN-MadhurNeural", rate="+10%")
    await communicate.save("voice.mp3")

tts_ok = False
for attempt in range(3):
    try:
        asyncio.run(make_audio())
        tts_ok = True
        break
    except Exception as e:
        print(f"Edge-TTS attempt {attempt + 1} retrying:", e)
        time.sleep(3)

if not tts_ok:
    print("Using gTTS backup voice...")
    gTTS(text=script, lang="hi", tld="co.in").save("voice.mp3")

voice_audio = AudioFileClip("voice.mp3")
duration = voice_audio.duration

if os.path.exists("bg.mp3"):
    bg_raw = AudioFileClip("bg.mp3").volumex(0.10)
    bg_fitted = audio_loop(bg_raw, duration=duration) if bg_raw.duration < duration else bg_raw.subclip(0, duration)
    final_audio = CompositeAudioClip([voice_audio, bg_fitted]).set_fps(44100)
else:
    final_audio = voice_audio
# 5. Build Background Video (Real Candlestick Chart OR Pixabay Clips)
if mode == "PAPER_TRADE" and os.path.exists("chart.png"):
    bg_video = ImageClip("chart.png").resize((1080, 1920)).set_duration(duration).set_audio(final_audio)
else:
    pixabay_endpoint = f"https://pixabay{'.'}com/api/videos/"
    hits = []
    for q_term in [keyword, "stock market finance", "technology"]:
        try:
            p_res = requests.get(
                pixabay_endpoint,
                params={"key": os.environ["PIXABAY_API_KEY"], "q": q_term, "per_page": 8},
                timeout=20,
            ).json()
            hits.extend(p_res.get("hits", []))
            if len(hits) >= 4:
                break
        except Exception as e:
            print("Pixabay fetch warning:", e)

    random.shuffle(hits)
    raw_clips = []
    total_vid_dur = 0

    for vid in hits:
        if total_vid_dur >= duration + 2:
            break
        try:
            v_url = vid["videos"]["medium"]["url"]
            fname = f"clip_{len(raw_clips)}.mp4"
            with open(fname, "wb") as f:
                f.write(requests.get(v_url, timeout=30).content)
            c = VideoFileClip(fname).without_audio().resize(height=1920)
            if c.w < 1080:
                c = c.resize(width=1080)
            c = c.crop(x_center=c.w / 2, y_center=c.h / 2, width=1080, height=1920)
            raw_clips.append(c)
            total_vid_dur += c.duration
        except Exception as e:
            print("Skipping bad clip:", e)

    if not raw_clips:
        raise RuntimeError("No valid video clips downloaded from Pixabay.")

    clips = list(raw_clips)
    while sum(c.duration for c in clips) < duration:
        clips.extend(raw_clips)

    bg_video = concatenate_videoclips(clips, method="compose").subclip(0, duration).set_audio(final_audio)

# 6. Burn Subtitles + Permanent SEBI Educational Disclaimer Banner
words = script.split()
chunks = [" ".join(words[i : i + 4]) for i in range(0, len(words), 4)]
chunk_dur = duration / max(len(chunks), 1)
txt_clips = [bg_video]

sub_y = 1480 if mode == "PAPER_TRADE" else 1250
for idx, text in enumerate(chunks):
    txt = TextClip(
        text,
        fontsize=62,
        color="yellow",
        stroke_color="black",
        stroke_width=3,
        font="DejaVu-Sans-Bold",
        method="caption",
        size=(920, None),
    )
    txt = txt.set_position(("center", sub_y)).set_start(idx * chunk_dur).set_duration(chunk_dur)
    txt_clips.append(txt)

disclaimer_txt = TextClip(
    "EDUCATIONAL PAPER TRADE STUDY ONLY | NOT SEBI REGISTERED ADVICE",
    fontsize=28,
    color="white",
    bg_color="black",
    method="caption",
    size=(1000, None),
).set_position(("center", 1780)).set_duration(duration)
txt_clips.append(disclaimer_txt)

final_video = CompositeVideoClip(txt_clips)
final_video.write_videofile(
    "short.mp4",
    fps=30,
    codec="libx264",
    audio_codec="aac",
    ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    threads=2,
    logger=None,
)
print("Video rendered successfully!")

# 7. Auto-Upload to YouTube & Save to Self-Learning Memory
sebi_desc = (
    "\n\nDISCLAIMER: This video is strictly for educational and paper-trading study purposes only. "
    "We are not SEBI-registered investment advisors. Options trading carries high market risk."
)

body = {
    "snippet": {
        "title": title,
        "description": f"{script}{sebi_desc}\n\n#Nifty50 #OptionTrading #PaperTrading #Shorts #StockMarketIndia",
        "tags": ["Nifty 50", "Option Trading", "Paper Trading", "Stock Market India", "Shorts"],
        "categoryId": "27",
    },
    "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False},
}

media = MediaFileUpload("short.mp4", chunksize=-1, resumable=True)
yt_res = youtube.videos().insert(part="snippet,status", body=body, media_body=media).execute()
new_vid_id = yt_res.get("id")
print("YouTube Uploaded Successfully! Video ID:", new_vid_id)

memory_data.append({"id": new_vid_id, "title": title, "views": 0})
with open(MEMORY_FILE, "w", encoding="utf-8") as f:
    json.dump(memory_data[-50:], f, indent=2, ensure_ascii=False)
# 8. Auto-Publish Same Video to Instagram Reels via Make.com Webhook
make_webhook = os.environ.get("MAKE_WEBHOOK_URL", "").strip()
gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
repo_name = os.environ.get("REPO_NAME", "").strip()

if make_webhook and gh_token and repo_name:
    try:
        print("Hosting MP4 temporarily on GitHub for Make.com Instagram Reel...")
        gh_headers = {"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json"}
        contents_api = f"https://api.github{'.'}com/repos/{repo_name}/contents/temp_reel.mp4"

        existing = requests.get(contents_api, headers=gh_headers).json()
        with open("short.mp4", "rb") as f:
            b64_video = base64.b64encode(f.read()).decode("utf-8")

        put_payload = {"message": "chore: upload temp reel", "content": b64_video}
        if "sha" in existing:
            put_payload["sha"] = existing["sha"]

        requests.put(contents_api, headers=gh_headers, json=put_payload).json()
        public_mp4_url = f"https://raw.githubusercontent{'.'}com/{repo_name}/main/temp_reel.mp4?t={int(time.time())}"

        ig_caption = (
            f"{title.replace('#Shorts', '').strip()}\n\n"
            f"{script}\n\n"
            "DISCLAIMER: Educational & Paper-Trade Study Only. Not SEBI Registered Advice.\n\n"
            "#Nifty50 #OptionTrading #PaperTrading #StockMarketIndia #PriceAction #BankNifty"
        )

        wh_res = requests.post(
            make_webhook,
            json={"video_url": public_mp4_url, "caption": ig_caption},
            timeout=30,
        )
        print("Sent to Make.com Instagram Webhook! Status:", wh_res.status_code)

        # Wait 45s so Make.com finishes downloading temp_reel.mp4 before cleanup
        time.sleep(45)
        del_check = requests.get(contents_api, headers=gh_headers).json()
        if "sha" in del_check:
            requests.delete(contents_api, headers=gh_headers, json={"message": "chore: cleanup temp reel", "sha": del_check["sha"]})

    except Exception as e:
        print("Make.com Instagram webhook error:", e)
