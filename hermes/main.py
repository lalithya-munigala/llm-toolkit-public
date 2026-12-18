import asyncio
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv()

from hermes import limits, store  # noqa: E402
from hermes.athena_bridge import POOL, answer_question  # noqa: E402
from hermes.chunks import split_message  # noqa: E402
from hermes.setup_data import ensure_database  # noqa: E402
from hermes.voice import MAX_BYTES, MAX_SECONDS, transcribe  # noqa: E402

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
SECRET = os.environ["WEBHOOK_SECRET"]

log = logging.getLogger("hermes")

ptb = (
    Application.builder()
    .token(TOKEN)
    .updater(None)
    .connect_timeout(30)
    .read_timeout(30)
    .write_timeout(30)
    .pool_timeout(30)
    .build()
)


async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Hi, I am Hermes. Ask me about my lecture notes (Theory of Computation) "
        "or anything else, and I will answer with sources. You can also send a voice message."
    )


async def handle_question(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> None:
    """Answer one question with Athena. Used for typed text and for transcribed voice messages."""
    chat_id = update.effective_chat.id

    if limits.used_today(chat_id) >= limits.DAILY_LIMIT:
        await update.message.reply_text(
            f"You have used today's {limits.DAILY_LIMIT} messages. Please try again tomorrow."
        )
        return

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    history = store.last_turns(chat_id, 6)
    loop = asyncio.get_running_loop()
    try:
        reply = await loop.run_in_executor(POOL, answer_question, text, history)
    except Exception:
        log.exception("Athena failed")
        limits.record(chat_id, len(text), 0)
        await update.message.reply_text("Sorry, something went wrong. Please try again in a minute.")
        return

    limits.record(chat_id, len(text), len(reply))
    store.add_message(chat_id, "user", text)
    store.add_message(chat_id, "assistant", reply)
    for part in split_message(reply):
        await update.message.reply_text(part)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await handle_question(update, context, update.message.text)


async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    voice = update.message.voice

    if limits.used_today(chat_id) >= limits.DAILY_LIMIT:
        await update.message.reply_text(
            f"You have used today's {limits.DAILY_LIMIT} messages. Please try again tomorrow."
        )
        return
    if (voice.duration and voice.duration > MAX_SECONDS) or (voice.file_size and voice.file_size > MAX_BYTES):
        await update.message.reply_text(f"Please send a voice message shorter than {MAX_SECONDS} seconds.")
        return

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    try:
        tg_file = await voice.get_file()
        audio = bytes(await tg_file.download_as_bytearray())
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(POOL, transcribe, audio, voice.mime_type or "audio/ogg")
    except Exception:
        log.exception("Voice transcription failed")
        await update.message.reply_text(
            "Sorry, I could not process that voice message. Please try again or type your question."
        )
        return

    if not text:
        await update.message.reply_text("I could not hear any speech in that voice message.")
        return

    await update.message.reply_text(f"I heard: {text}")
    await handle_question(update, context, text)


ptb.add_handler(CommandHandler("start", on_start))
ptb.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
ptb.add_handler(MessageHandler(filters.VOICE, on_voice))


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_database()
    await ptb.initialize()
    me = await ptb.bot.get_me()
    print(f"Bot connected as @{me.username}")
    await ptb.start()
    yield
    await ptb.stop()
    await ptb.shutdown()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/webhook/{secret}")
async def webhook(secret: str, request: Request, background: BackgroundTasks):
    if secret != SECRET:
        raise HTTPException(status_code=404)
    update = Update.de_json(await request.json(), ptb.bot)
    if not store.first_time_seeing(update.update_id):
        return {"ok": True, "duplicate": True}
    background.add_task(ptb.process_update, update)
    return {"ok": True}