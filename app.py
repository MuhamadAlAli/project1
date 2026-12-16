from flask import Flask, request, jsonify, session, g, send_from_directory, make_response
from werkzeug.security import generate_password_hash, check_password_hash
import psycopg2
import psycopg2.extras
import json
import os
import re
import pandas as pd
import io
import importlib
import textwrap
import urllib.request
import urllib.parse
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
import arabic_reshaper
from flask import send_file
from bidi.algorithm import get_display
import ml_models
from flask import Flask, render_template, jsonify
from flask import request
from youtube_collector.collector import collect, collect_from_video
DATABASE_URL = os.environ.get('DATABASE_URL', 'postgresql://postgres:123456@localhost/sentiment_analysis')
SECRET_KEY = os.environ.get('SECRET_KEY', 'change-this-secret')

app = Flask(__name__, static_folder='.', static_url_path='', template_folder=".")
app.secret_key = SECRET_KEY
LAST_COLLECTED_COMMENTS = None
KEYWORDS_POSITIVE = ['جميل', 'رائع', 'ممتاز', 'سعيد', 'سهل', 'محب', 'احب', 'نجاح', 'حلو', 'شكر', 'شكرًا', 'يسعدني']
KEYWORDS_NEGATIVE = ['سيئ', 'حزين', 'كرهت', 'صعب', 'خطأ', 'غضب', 'مشكلة', 'سيئة', 'مزعج', 'فشل', 'أسوأ', 'مشاكل']
EMOTION_KEYWORDS = {
    'فرح': ['فرح', 'مبتهج', 'سعيد', 'سرور', 'ممتاز', 'رائع', 'حب', 'ممتنة', 'مُسعد'],
    'غضب': ['غضب', 'غاضب', 'مستفز', 'مزعج', 'سيء', 'كرهت', 'غضبان', 'محبط', 'غضب شديد'],
    'حزن': ['حزين', 'حزن', 'مكسور', 'أسف', 'مؤسف', 'بكيت', 'متألم', 'موحشة']
}
MODEL_PREDICTOR = None
def clean_comment(text):
    if pd.isna(text):
        return None

    text = str(text).strip()

    # حذف التعليقات الفارغة
    if not text:
        return None

    # حذف الروابط
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # حذف المنشن
    text = re.sub(r'@\w+', '', text)

    # إزالة # مع الاحتفاظ بالكلمة
    text = re.sub(r'#(\w+)', r'\1', text)

    # إزالة HTML
    text = re.sub(r'<.*?>', '', text)

    # إزالة التشكيل
    text = re.sub(r'[\u0617-\u061A\u064B-\u0652]', '', text)

    # توحيد بعض الحروف
    text = (text.replace("أ", "ا")
                .replace("إ", "ا")
                .replace("آ", "ا")
                .replace("ى", "ي"))

    # إزالة المسافات الزائدة
    text = re.sub(r'\s+', ' ', text).strip()

    return text if text else None

def is_arabic(text, threshold=0.5):
    letters = re.findall(r'[A-Za-z\u0600-\u06FF]', text)

    if not letters:
        return False

    arabic = re.findall(r'[\u0600-\u06FF]', text)

    return (len(arabic) / len(letters)) >= threshold
@app.route('/api/batch-youtube', methods=['POST'])
def batch_youtube():

    data = request.get_json() or {}

    comments = data.get("comments", [])

    print("عدد التعليقات:", len(comments))
    print("أول تعليق:", comments[0] if comments else "لا يوجد")

    results = []

    for item in comments:

        text = item.get("comment", "")

        if not text:
            continue

        result = analyze_text(text)

        results.append({
            "text": text,
            "sentiment": result["sentiment"],
            "sentiment_confidence": result.get("sentiment_confidence", 0),
            "emotion": result.get("emotion", "محايد"),
            "emotion_confidence": result.get("emotion_confidence", 0)
        })

    summary = summary_of_tweets(results)

    return jsonify({
        "results": results,
        "summary": summary
    })
@app.route("/analyze-collected", methods=["POST"])
def analyze_collected():

    if LAST_COLLECTED_COMMENTS is None:
        return jsonify({
            "success": False,
            "message": "لا توجد تعليقات للتحليل"
        }),400


    return jsonify({
        "success": True,
        "redirect": "/batch-analysis"
    })
@app.route("/batch-analysis")
def batch_analysis():

    global LAST_COLLECTED_COMMENTS

    comments = []

    if LAST_COLLECTED_COMMENTS is not None:
        comments = LAST_COLLECTED_COMMENTS.to_dict(orient="records")

    print("إرسال التعليقات للصفحة:", len(comments))

    return render_template(
        "batch.html",
        comments=comments
    )
class ModelPredictionError(Exception):
    pass


def set_model_predictor(predictor):
    if not callable(predictor):
        raise TypeError('Model predictor must be callable')
    global MODEL_PREDICTOR
    MODEL_PREDICTOR = predictor


def load_model_predictor():
    predictor_path = os.environ.get('MODEL_PREDICTOR_PATH', '').strip()
    if not predictor_path:
        return
    module_name, separator, function_name = predictor_path.partition(':')
    if not separator or not module_name or not function_name:
        raise RuntimeError('MODEL_PREDICTOR_PATH must use module_name:function_name')
    module = importlib.import_module(module_name)
    set_model_predictor(getattr(module, function_name))


def normalize_model_prediction(text, prediction):
    if not isinstance(prediction, dict):
        raise ValueError('Model prediction must be a dictionary')
    sentiment = str(prediction.get('sentiment') or prediction.get('label') or 'محايد').strip()
    sentiment = {
        'positive': 'إيجابي',
        'negative': 'سلبي',
        'neutral': 'محايد',
        'POSITIVE': 'إيجابي',
        'NEGATIVE': 'سلبي',
        'NEUTRAL': 'محايد'
    }.get(sentiment, sentiment)
    if sentiment not in ('إيجابي', 'سلبي', 'محايد'):
        raise ValueError('Model sentiment must be إيجابي أو سلبي أو محايد')
    sentiment_confidence = float(prediction.get('sentiment_confidence', prediction.get('confidence', 0.75)))
    if sentiment_confidence > 1:
        sentiment_confidence /= 100
    emotion = str(prediction.get('emotion') or 'محايد').strip()
    emotion_confidence = float(prediction.get('emotion_confidence', prediction.get('confidence', 0.75)))
    if emotion_confidence > 1:
        emotion_confidence /= 100
    return {
        'text': text,
        'sentiment': sentiment,
        'sentiment_confidence': round(max(0, min(sentiment_confidence, 1)), 2),
        'emotion': emotion,
        'emotion_confidence': round(max(0, min(emotion_confidence, 1)), 2)
    }


def get_db():
    if 'db' not in g:
        try:
            g.db = psycopg2.connect(DATABASE_URL)
            g.db.autocommit = False
        except psycopg2.Error as e:
            print(f'Database connection error: {e}')
            raise
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop('db', None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    cursor = db.cursor()
    try:
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('admin','user')),
            created_at TEXT NOT NULL
        );
        ''')
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS cases (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id),
            UNIQUE(user_id, name)
        );
        ''')
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS results (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL,
            case_id INTEGER,
            query TEXT NOT NULL,
            payload TEXT NOT NULL,
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id),
            FOREIGN KEY(case_id) REFERENCES cases(id)
        );
        ''')
        cursor.execute('ALTER TABLE results ADD COLUMN IF NOT EXISTS case_id INTEGER REFERENCES cases(id);')
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS search_queries (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL,
            query TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'twitter_sample',
            language TEXT NOT NULL DEFAULT 'ar',
            item_count INTEGER NOT NULL DEFAULT 12,
            period TEXT NOT NULL DEFAULT 'all',
            payload TEXT NOT NULL,
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        ''')
        db.commit()
        seed_admin()
    except psycopg2.Error as e:
        db.rollback()
        print(f'Database initialization error: {e}')
    finally:
        cursor.close()


def seed_admin():
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        cursor.execute('SELECT id FROM users WHERE username=%s', ('admin',))
        if cursor.fetchone() is None:
            password = os.environ.get('ADMIN_PASSWORD', 'Admin1234!')
            cursor.execute(
                'INSERT INTO users (username, password_hash, role, created_at) VALUES (%s, %s, %s, %s)',
                ('admin', generate_password_hash(password), 'admin', datetime.utcnow().isoformat())
            )
            db.commit()
            print('Seeded admin user: admin')
    except psycopg2.Error as e:
        db.rollback()
        print(f'Seed admin error: {e}')
    finally:
        cursor.close()


def current_user():
    user_id = session.get('user_id')
    if not user_id:
        return None
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        cursor.execute('SELECT id, username, role FROM users WHERE id=%s', (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        cursor.close()


def get_or_create_case(user_id, name):
    name = (name or '').strip()
    if not name:
        return None
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        cursor.execute('SELECT id FROM cases WHERE user_id=%s AND name=%s', (user_id, name))
        row = cursor.fetchone()
        if row:
            return row['id']
        cursor.execute(
            'INSERT INTO cases (user_id, name, created_at) VALUES (%s, %s, %s) RETURNING id',
            (user_id, name, datetime.utcnow().isoformat())
        )
        case_id = cursor.fetchone()['id']
        db.commit()
        return case_id
    except psycopg2.Error:
        db.rollback()
        raise
    finally:
        cursor.close()


def login_required(fn):
    def wrapper(*args, **kwargs):
        if current_user() is None:
            return jsonify({'error': 'unauthorized'}), 401
        return fn(*args, **kwargs)
    wrapper.__name__ = fn.__name__
    return wrapper


def admin_required(fn):
    def wrapper(*args, **kwargs):
        user = current_user()
        if user is None or user['role'] != 'admin':
            return jsonify({'error': 'unauthorized'}), 403
        return fn(*args, **kwargs)
    wrapper.__name__ = fn.__name__
    return wrapper


def detect_emotion(text):
    text_lower = text.lower()
    counts = {'فرح': 0, 'غضب': 0, 'حزن': 0}
    for emotion, keywords in EMOTION_KEYWORDS.items():
        for word in keywords:
            if word in text_lower:
                counts[emotion] += 1
    best_emotion = max(counts, key=counts.get)
    if counts[best_emotion] == 0:
        return {'emotion': 'محايد', 'confidence': 0.56}
    confidence = min(0.94, 0.6 + counts[best_emotion] * 0.12)
    return {'emotion': best_emotion, 'confidence': round(confidence, 2)}

PDF_FONT_NAME = None


def pdf_font_name():
    global PDF_FONT_NAME
    if PDF_FONT_NAME:
        return PDF_FONT_NAME

    font_candidates = [
        os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts', 'arial.ttf'),
        os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts', 'times.ttf')
    ]
    for path in font_candidates:
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont('ArabicFont', path))
                PDF_FONT_NAME = 'ArabicFont'
                return PDF_FONT_NAME
            except Exception:
                continue

    PDF_FONT_NAME = 'Helvetica'
    return PDF_FONT_NAME


def render_pdf_text(text):
    if not text:
        return ''
    try:
        if any('\u0600' <= ch <= '\u06FF' or '\u0750' <= ch <= '\u077F' for ch in text):
            shaped = arabic_reshaper.reshape(text)
            return get_display(shaped)
    except Exception:
        pass
    return text


def wrap_pdf_text(text, width=80):
    return textwrap.wrap(text, width=width)


def build_pdf_report(username, query, source, language, period, tweets, summary):
    buffer = io.BytesIO()
    width, height = A4
    c = canvas.Canvas(buffer, pagesize=A4)
    font = pdf_font_name()
    margin = 20

    c.setFont(font, 16)
    c.drawRightString(width - margin, height - 30, render_pdf_text('تقرير تحليل المشاعر'))

    c.setFont(font, 11)
    y = height - 60
    metadata_lines = [
        f'المستخدم: {username}',
        f'الموضوع: {query}',
        f'المصدر: {source}',
        f'اللغة: {language}',
        f'الفترة: {period}',
        f'إجمالي النتائج: {sum(summary.get("sentiment", {}).values())}',
        f'إيجابي: {summary.get("sentiment", {}).get("إيجابي", 0)}',
        f'سلبي: {summary.get("sentiment", {}).get("سلبي", 0)}',
        f'محايد: {summary.get("sentiment", {}).get("محايد", 0)}',
        f'فرح: {summary.get("emotion", {}).get("فرح", 0)}',
        f'غضب: {summary.get("emotion", {}).get("غضب", 0)}',
        f'حزن: {summary.get("emotion", {}).get("حزن", 0)}'
    ]
    for line in metadata_lines:
        if y < 80:
            c.showPage()
            c.setFont(font, 11)
            y = height - 40
        c.drawRightString(width - margin, y, render_pdf_text(line))
        y -= 16

    y -= 10
    c.setFont(font, 12)
    c.drawRightString(width - margin, y, render_pdf_text('أهم نتائج التحليل'))
    y -= 18

    for idx, item in enumerate(tweets[:10], start=1):
        text = item.get('text', '')
        line = f'{idx}. {item.get("sentiment", "")}, {item.get("emotion", "")}, {round((item.get("sentiment_confidence", item.get("confidence", 0)) or 0) * 100)}%'
        wrapped_title = wrap_pdf_text(render_pdf_text(line), 100)
        wrapped_text = wrap_pdf_text(render_pdf_text(text), 80)
        if y < 80:
            c.showPage()
            c.setFont(font, 11)
            y = height - 40
        for subline in wrapped_title:
            c.drawRightString(width - margin, y, subline)
            y -= 14
            if y < 80:
                c.showPage()
                c.setFont(font, 11)
                y = height - 40
        for subline in wrapped_text:
            c.drawRightString(width - margin, y, subline)
            y -= 12
            if y < 80:
                c.showPage()
                c.setFont(font, 11)
                y = height - 40
        y -= 10

    c.save()
    return buffer.getvalue()


def parse_uploaded_texts(file):
    header_names = {'text', 'tweet', 'comment', 'review', 'النص', 'تعليق', 'التعليق', 'المراجعة'}

    def clean_rows(values):
        texts = [str(value).strip() for value in values if value is not None and str(value).strip()]
        if texts and texts[0].strip().lower() in header_names:
            return texts[1:]
        return texts

    filename = file.filename.lower()
    if filename.endswith('.csv') or filename.endswith('.tsv'):
        import csv
        text_data = file.read().decode('utf-8', errors='replace')
        delimiter = '\t' if filename.endswith('.tsv') else ','
        reader = csv.reader(io.StringIO(text_data), delimiter=delimiter)
        return clean_rows(row[0] for row in reader if row)
    if filename.endswith('.xlsx'):
        from openpyxl import load_workbook
        workbook = load_workbook(io.BytesIO(file.read()), read_only=True, data_only=True)
        sheet = workbook.active
        return clean_rows(row[0] for row in sheet.iter_rows(values_only=True) if row)
    if filename.endswith('.xls'):
        import xlrd
        workbook = xlrd.open_workbook(file_contents=file.read())
        sheet = workbook.sheet_by_index(0)
        values = [sheet.cell_value(row_index, 0) for row_index in range(sheet.nrows) if sheet.ncols > 0]
        return clean_rows(values)
    raise ValueError('الرجاء رفع ملف CSV أو TSV أو Excel صالح')


SENTIMENT_LABEL_MAP = {
    'positive': 'إيجابي',
    'negative': 'سلبي',
    'neutral': 'محايد'
}
EMOTION_LABEL_MAP = {
    'joy': 'فرح',
    'anger': 'غضب',
    'sadness': 'حزن',
    'neutral': 'محايد'
}


def analyze_text(text):
    if ml_models.models_ready():
        prediction = ml_models.analyze(text)
        sentiment_label = SENTIMENT_LABEL_MAP.get(prediction['sentiment']['label'], 'محايد')
        emotion_label = EMOTION_LABEL_MAP.get(prediction['emotion']['label'], 'محايد')
        return {
            'text': text,
            'sentiment': sentiment_label,
            'sentiment_confidence': round(prediction['sentiment']['score'], 2),
            'emotion': emotion_label,
            'emotion_confidence': round(prediction['emotion']['score'], 2)
        }

    if MODEL_PREDICTOR is not None:
        try:
            return normalize_model_prediction(text, MODEL_PREDICTOR(text))
        except Exception as e:
            raise ModelPredictionError(f'Model prediction failed: {e}') from e

    text_lower = text.lower()
    score = 0
    for word in KEYWORDS_POSITIVE:
        if word in text_lower:
            score += 1
    for word in KEYWORDS_NEGATIVE:
        if word in text_lower:
            score -= 1
    if score > 0:
        sentiment = 'إيجابي'
        confidence = min(0.96, 0.6 + score * 0.12)
    elif score < 0:
        sentiment = 'سلبي'
        confidence = min(0.96, 0.6 + abs(score) * 0.12)
    else:
        sentiment = 'محايد'
        confidence = 0.58
    emotion_result = detect_emotion(text)
    return {
        'text': text,
        'sentiment': sentiment,
        'sentiment_confidence': round(confidence, 2),
        'emotion': emotion_result['emotion'],
        'emotion_confidence': emotion_result['confidence']
    }


def fetch_reddit_comments(query, count=12, period='all'):
    query = query.strip()
    if not query:
        return []
    query_params = {
        'q': query,
        'sort': 'new',
        'limit': min(25, max(5, count * 2))
    }
    if period != 'all':
        query_params['t'] = {'24h': 'day', '7d': 'week', '30d': 'month'}.get(period, 'all')
    url = 'https://www.reddit.com/search.json?' + urllib.parse.urlencode(query_params)
    headers = {'User-Agent': 'Mozilla/5.0 (compatible; SentimentAnalyzer/1.0)'}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode('utf-8', errors='ignore'))
    except Exception:
        return []

    comments = []
    def gather_comments(items):
        for item in items:
            if item.get('kind') != 't1':
                continue
            body = item['data'].get('body', '').strip()
            if body:
                comments.append(body)
            if len(comments) >= count:
                return
            if item['data'].get('replies') and isinstance(item['data']['replies'], dict):
                gather_comments(item['data']['replies']['data'].get('children', []))
            if len(comments) >= count:
                return

    for child in data.get('data', {}).get('children', []):
        post_id = child['data'].get('id')
        if not post_id or len(comments) >= count:
            continue
        try:
            comments_url = f'https://www.reddit.com/comments/{post_id}.json?limit=20'
            req = urllib.request.Request(comments_url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                thread = json.loads(resp.read().decode('utf-8', errors='ignore'))
            if len(thread) > 1:
                gather_comments(thread[1].get('data', {}).get('children', []))
        except Exception:
            continue
        if len(comments) >= count:
            break

    return comments[:count]


def build_twitter_sample(query):
    query = query.strip()
    examples = [
        f'التعليقات حول {query} تبدو إيجابية للغاية.',
        f'هناك مشكلة واضحة في {query} تحتاج إلى حل سريع.',
        f'الجمهور متحمس تجاه {query} بعد التحديث الأخير.',
        f'التجربة مع {query} كانت مخيبة للآمال.',
        f'مستوى الخدمة في {query} ممتاز وسريع.',
        f'الجانب السلبي في {query} يؤثر على الانطباع العام.',
        f'خدمة العملاء الخاصة بـ {query} جيدة ولكن هناك بعض النقاط.',
        f'عدد كبير من الناس يشكرون فريق {query}.',
        f'هذه القضية تحتاج إلى توعية أكبر في وسائل التواصل.',
        f'المستخدمون يصفون {query} بأنها مفيدة وسهلة الاستخدام.',
        f'هناك شكوى واحدة عن {query} تتعلق بالتأخير.',
        f'الجودة المرتفعة في {query} جعلت الناس يثقون أكثر.'
    ]
    tweets = []
    for idx, text in enumerate(examples, start=1):
        result = analyze_text(text)
        tweets.append({
            'id': idx,
            'text': text,
            'sentiment': result['sentiment'],
            'sentiment_confidence': result['sentiment_confidence'],
            'emotion': result['emotion'],
            'emotion_confidence': result['emotion_confidence']
        })
    return tweets


def summary_of_tweets(tweets):
    sentiment_counts = {'إيجابي': 0, 'سلبي': 0, 'محايد': 0}
    emotion_counts = {'فرح': 0, 'غضب': 0, 'حزن': 0, 'محايد': 0}
    for tweet in tweets:
        sentiment_counts[tweet['sentiment']] = sentiment_counts.get(tweet['sentiment'], 0) + 1
        emotion_counts[tweet['emotion']] = emotion_counts.get(tweet['emotion'], 0) + 1
    return {'sentiment': sentiment_counts, 'emotion': emotion_counts}


@app.route('/api/auth/login', methods=['POST'])
def login():
    payload = request.get_json() or {}
    username = payload.get('username', '').strip()
    password = payload.get('password', '').strip()
    if not username or not password:
        return jsonify({'error': 'الرجاء إدخال اسم المستخدم وكلمة المرور'}), 400
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        cursor.execute('SELECT id, username, password_hash, role FROM users WHERE username=%s', (username,))
        row = cursor.fetchone()
        if row is None or not check_password_hash(row['password_hash'], password):
            return jsonify({'error': 'بيانات تسجيل الدخول غير صحيحة'}), 401
        session.clear()
        session['user_id'] = row['id']
        return jsonify({'user': {'username': row['username'], 'role': row['role']}})
    finally:
        cursor.close()


@app.route('/api/auth/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'success': True})


@app.route('/api/auth/status')
def status():
    user = current_user()
    return jsonify({'user': user})


@app.route('/api/users', methods=['GET', 'POST'])
@admin_required
def manage_users():
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        if request.method == 'GET':
            cursor.execute('SELECT id, username, role, created_at FROM users ORDER BY id')
            rows = cursor.fetchall()
            return jsonify({'users': [dict(row) for row in rows]})
        data = request.get_json() or {}
        username = data.get('username', '').strip()
        password = data.get('password', '').strip()
        role = data.get('role', 'user')
        if not username or not password:
            return jsonify({'error': 'الرجاء إدخال اسم مستخدم وكلمة مرور'}), 400
        if role not in ('admin', 'user'):
            role = 'user'
        try:
            cursor.execute('INSERT INTO users (username, password_hash, role, created_at) VALUES (%s, %s, %s, %s)',
                           (username, generate_password_hash(password), role, datetime.utcnow().isoformat()))
            db.commit()
            return jsonify({'success': True})
        except psycopg2.IntegrityError:
            db.rollback()
            return jsonify({'error': 'اسم المستخدم موجود بالفعل'}), 409
    finally:
        cursor.close()


@app.route('/api/users/<int:user_id>', methods=['PUT', 'DELETE'])
@admin_required
def modify_user(user_id):
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        cursor.execute('SELECT id FROM users WHERE id=%s', (user_id,))
        if cursor.fetchone() is None:
            return jsonify({'error': 'المستخدم غير موجود'}), 404

        if request.method == 'PUT':
            data = request.get_json() or {}
            username = data.get('username', '').strip()
            password = data.get('password', '').strip()
            role = data.get('role', 'user').strip()
            if not username:
                return jsonify({'error': 'الرجاء إدخال اسم مستخدم'}), 400
            if role not in ('admin', 'user'):
                role = 'user'
            try:
                if password:
                    cursor.execute(
                        'UPDATE users SET username=%s, role=%s, password_hash=%s WHERE id=%s',
                        (username, role, generate_password_hash(password), user_id)
                    )
                else:
                    cursor.execute(
                        'UPDATE users SET username=%s, role=%s WHERE id=%s',
                        (username, role, user_id)
                    )
                db.commit()
                return jsonify({'success': True})
            except psycopg2.IntegrityError:
                db.rollback()
                return jsonify({'error': 'اسم المستخدم موجود بالفعل'}), 409

        if request.method == 'DELETE':
            current = current_user()
            if current and current['id'] == user_id:
                return jsonify({'error': 'لا يمكن حذف الحساب الحالي'}), 403
            cursor.execute('DELETE FROM users WHERE id=%s', (user_id,))
            db.commit()
            return jsonify({'success': True})
    finally:
        cursor.close()


@app.route('/api/search', methods=['POST'])
@login_required
def api_search():
    payload = request.get_json() or {}
    query = payload.get('query', '').strip()
    if not query:
        return jsonify({'error': 'الرجاء إدخال قضية للبحث'}), 400
    source = payload.get('source', 'reddit')
    language = payload.get('language', 'ar')
    try:
        item_count = int(payload.get('item_count', 12))
    except (TypeError, ValueError):
        item_count = 12
    period = payload.get('period', 'all')

    if source == 'reddit':
        texts = fetch_reddit_comments(query, item_count, period)
        if not texts:
            texts = [f'تعليق نموذجي عن {query} لإظهار النتائج.']
    else:
        texts = [f'التعليقات حول {query} تبدو إيجابية للغاية.',
                 f'هناك مشكلة واضحة في {query} تحتاج إلى حل سريع.',
                 f'الجمهور متحمس تجاه {query} بعد التحديث الأخير.',
                 f'التجربة مع {query} كانت مخيبة للآمال.',
                 f'مستوى الخدمة في {query} ممتاز وسريع.',
                 f'الجانب السلبي في {query} يؤثر على الانطباع العام.',
                 f'خدمة العملاء الخاصة بـ {query} جيدة ولكن هناك بعض النقاط.',
                 f'عدد كبير من الناس يشكرون فريق {query}.',
                 f'هذه القضية تحتاج إلى توعية أكبر في وسائل التواصل.',
                 f'المستخدمون يصفون {query} بأنها مفيدة وسهلة الاستخدام.',
                 f'هناك شكوى واحدة عن {query} تتعلق بالتأخير.',
                 f'الجودة المرتفعة في {query} جعلت الناس يثقون أكثر.']

    try:
        results = []
        for idx, text in enumerate(texts[:item_count], start=1):
            result = analyze_text(text)
            results.append({
                'id': idx,
                'text': text,
                'sentiment': result['sentiment'],
                'sentiment_confidence': result['sentiment_confidence'],
                'emotion': result['emotion'],
                'emotion_confidence': result['emotion_confidence']
            })
    except ModelPredictionError as e:
        return jsonify({'error': 'تعذر تنفيذ النموذج', 'details': str(e)}), 503
    summary = summary_of_tweets(results)
    return jsonify({
        'query': query,
        'source': source,
        'language': language,
        'item_count': item_count,
        'period': period,
        'tweets': results,
        'summary': summary
    })


@app.route('/api/batch', methods=['POST'])
@login_required
def api_batch():
    if 'file' not in request.files:
        return jsonify({'error': 'الرجاء رفع ملف CSV أو TSV أو Excel'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'الرجاء رفع ملف صالح'}), 400
    try:
        texts = parse_uploaded_texts(file)
        if not texts:
            return jsonify({'error': 'الملف فارغ أو لا يحتوي على نصوص'}), 400
        cleaned_texts = []
        seen = set()

        stats = {
            "original": len(texts),
            "empty": 0,
            "duplicate": 0,
            "non_arabic": 0
        }

        for text in texts:

            text = clean_comment(text)

            if not text:
                stats["empty"] += 1
                continue

            if not is_arabic(text):
                stats["non_arabic"] += 1
                continue

            if text in seen:
                stats["duplicate"] += 1
                continue

            seen.add(text)
            cleaned_texts.append(text)

        results = []

        for idx, text in enumerate(cleaned_texts, start=1):

            result = analyze_text(text)

            results.append({
                'id': idx,
                'text': text,
                'sentiment': result['sentiment'],
                'sentiment_confidence': result['sentiment_confidence'],
                'emotion': result['emotion'],
                'emotion_confidence': result['emotion_confidence']
            })
        summary = summary_of_tweets(results)

        stats["final"] = len(cleaned_texts)

        return jsonify({
            'results': results,
            'summary': summary,
            'cleaning': stats
        })

    except ModelPredictionError as e:
        return jsonify({'error': 'تعذر تنفيذ النموذج', 'details': str(e)}), 503

    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    except Exception as e:
        return jsonify({'error': f'خطأ في معالجة الملف: {str(e)}'}), 400

@app.route('/api/analyze', methods=['POST'])
@login_required
def api_analyze():
    payload = request.get_json() or {}
    text = str(payload.get('text', '')).strip()
    if not text:
        return jsonify({'error': 'الرجاء إدخال نص للتحليل'}), 400
    if not ml_models.models_ready():
        return jsonify({'error': 'النموذج غير جاهز بعد', 'details': ml_models.status()}), 503
    try:
        prediction = ml_models.analyze(text)
        return jsonify({
            'text': text,
            'sentiment': prediction['sentiment'],
            'emotion': prediction['emotion']
        })
    except ml_models.ModelsNotReadyError as e:
        return jsonify({'error': str(e)}), 503


@app.route('/api/models/status')
@login_required
def api_models_status():
    return jsonify(ml_models.status())


@app.route('/api/report/pdf', methods=['POST'])
@login_required
def api_report_pdf():
    payload = request.get_json() or {}
    query = payload.get('query', 'تحليل النتائج').strip()
    source = payload.get('source', 'csv')
    language = payload.get('language', 'ar')
    period = payload.get('period', 'all')
    tweets = payload.get('tweets') or []
    summary = payload.get('summary') or {}
    if not tweets or not summary:
        return jsonify({'error': 'بيانات التقرير غير كاملة'}), 400
    user = current_user()
    pdf_bytes = build_pdf_report(user['username'], query, source, language, period, tweets, summary)
    filename = f'{user["username"]}_report_{datetime.utcnow().strftime("%Y%m%d%H%M%S")}.pdf'
    response = make_response(pdf_bytes)
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    return response


@app.route('/api/results/save', methods=['POST'])
@login_required
def save_results():
    payload = request.get_json() or {}
    query = payload.get('query', '').strip()
    tweets = payload.get('tweets')
    summary = payload.get('summary')
    source = payload.get('source', 'twitter_sample')
    language = payload.get('language', 'ar')
    period = payload.get('period', 'all')
    case_id = payload.get('case_id')
    case_name = (payload.get('case_name') or '').strip()
    if not query or not tweets or not summary:
        return jsonify({'error': 'بيانات الحفظ غير كاملة'}), 400
    try:
        item_count = int(payload.get('item_count') or len(tweets) or 12)
    except (TypeError, ValueError):
        item_count = len(tweets)
    user = current_user()
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        if case_id:
            cursor.execute('SELECT id FROM cases WHERE id=%s AND user_id=%s', (case_id, user['id']))
            if cursor.fetchone() is None:
                return jsonify({'error': 'القضية غير موجودة'}), 404
        elif case_name:
            case_id = get_or_create_case(user['id'], case_name)
        else:
            case_id = get_or_create_case(user['id'], query)

        cursor.execute('INSERT INTO results (user_id, case_id, query, payload, summary, created_at) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id',
                       (user['id'], case_id, query, json.dumps(tweets, ensure_ascii=False), json.dumps(summary, ensure_ascii=False), datetime.utcnow().isoformat()))
        result_id = cursor.fetchone()['id']
        cursor.execute('INSERT INTO search_queries (user_id, query, source, language, item_count, period, payload, summary, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)',
                       (user['id'], query, source, language, item_count, period, json.dumps(tweets, ensure_ascii=False), json.dumps(summary, ensure_ascii=False), datetime.utcnow().isoformat()))
        db.commit()
        return jsonify({'success': True, 'result_id': result_id, 'case_id': case_id})
    except psycopg2.Error as e:
        db.rollback()
        return jsonify({'error': f'خطأ في الحفظ: {str(e)}'}), 500
    finally:
        cursor.close()


@app.route('/api/results/history', methods=['GET'])
@login_required
def results_history():
    user = current_user()
    case_id = request.args.get('case_id')
    if case_id:
        try:
            case_id = int(case_id)
        except ValueError:
            return jsonify({'error': 'case_id غير صالح'}), 400
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        if case_id:
            cursor.execute('''
                SELECT r.id, r.query, r.summary, r.created_at, r.case_id, c.name AS case_name
                FROM results r LEFT JOIN cases c ON c.id = r.case_id
                WHERE r.user_id=%s AND r.case_id=%s ORDER BY r.id ASC
            ''', (user['id'], case_id))
        else:
            cursor.execute('''
                SELECT r.id, r.query, r.summary, r.created_at, r.case_id, c.name AS case_name
                FROM results r LEFT JOIN cases c ON c.id = r.case_id
                WHERE r.user_id=%s ORDER BY r.id DESC
            ''', (user['id'],))
        rows = cursor.fetchall()
        history = []
        for row in rows:
            history.append({
                'id': row['id'],
                'query': row['query'],
                'summary': json.loads(row['summary']),
                'created_at': row['created_at'],
                'case_id': row['case_id'],
                'case_name': row['case_name']
            })
        return jsonify({'history': history})
    finally:
        cursor.close()
@app.route('/api/results/<int:result_id>/report', methods=['GET'])
@login_required
def result_report(result_id):

    user = current_user()

    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)

    try:

        cursor.execute('''
            SELECT 
                r.id,
                r.query,
                r.summary,
                r.created_at,
                r.case_id,
                c.name AS case_name
            FROM results r
            LEFT JOIN cases c ON c.id = r.case_id
            WHERE r.id=%s AND r.user_id=%s
        ''', (result_id, user['id']))

        row = cursor.fetchone()

        if not row:
            return jsonify({
                "error": "التحليل غير موجود"
            }), 404


        return jsonify({

            "id": row['id'],

            "query": row['query'],

            "summary": (
                row['summary']
                if isinstance(row['summary'], dict)
                else json.loads(row['summary'])
            ),

            "tweets": [],

            "created_at": str(row['created_at']),

            "case_id": row['case_id'],

            "case_name": row['case_name']

        })


    finally:
        cursor.close()

@app.route('/api/cases', methods=['GET', 'POST'])
@login_required
def manage_cases():
    user = current_user()
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        if request.method == 'GET':
            cursor.execute('''
                SELECT c.id, c.name, c.created_at, COUNT(r.id) AS analysis_count, MAX(r.created_at) AS last_analysis_at
                FROM cases c LEFT JOIN results r ON r.case_id = c.id
                WHERE c.user_id=%s
                GROUP BY c.id, c.name, c.created_at
                ORDER BY c.id DESC
            ''', (user['id'],))
            rows = cursor.fetchall()
            return jsonify({'cases': [dict(row) for row in rows]})

        payload = request.get_json() or {}
        name = (payload.get('name') or '').strip()
        if not name:
            return jsonify({'error': 'الرجاء إدخال اسم القضية'}), 400
        try:
            case_id = get_or_create_case(user['id'], name)
            return jsonify({'success': True, 'case_id': case_id})
        except psycopg2.Error as e:
            return jsonify({'error': f'خطأ في إنشاء القضية: {str(e)}'}), 500
    finally:
        cursor.close()
@app.route('/api/cases/<int:case_id>/report', methods=['GET'])
@login_required
def case_report(case_id):
    user = current_user()

    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)

    try:

        # جلب القضية والتأكد أنها للمستخدم الحالي
        cursor.execute('''
            SELECT id, name
            FROM cases
            WHERE id=%s AND user_id=%s
        ''', (case_id, user['id']))

        case = cursor.fetchone()

        if not case:
            return jsonify({
                "error": "القضية غير موجودة"
            }), 404


        # جلب كل التحليلات التابعة للقضية
        cursor.execute('''
            SELECT 
                id,
                query,
                summary,
                created_at
            FROM results
            WHERE case_id=%s AND user_id=%s
            ORDER BY created_at ASC
        ''', (case_id, user['id']))

        rows = cursor.fetchall()


        analyses = []

        for row in rows:

            analyses.append({
                    "id": row['id'],
                    "query": row['query'],
                    "summary": row['summary'] if isinstance(row['summary'], dict) else json.loads(row['summary']),
                    "created_at": str(row['created_at']) if row['created_at'] else None
                })


        return jsonify({

            "case_id": case['id'],
            "case_name": case['name'],

            # لكي يتوافق مع report.html
            "query": case['name'],

            "tweets": [],

            "summary": {

                "analyses": analyses

            },

            "analyses": analyses

        })


    finally:
        cursor.close()
@app.route('/api/cases/<int:case_id>', methods=['GET', 'DELETE'])
@login_required
def case_detail(case_id):
    user = current_user()
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        cursor.execute('SELECT id, name, created_at FROM cases WHERE id=%s AND user_id=%s', (case_id, user['id']))
        case = cursor.fetchone()
        if case is None:
            return jsonify({'error': 'القضية غير موجودة'}), 404

        if request.method == 'DELETE':
            cursor.execute('UPDATE results SET case_id=NULL WHERE case_id=%s AND user_id=%s', (case_id, user['id']))
            cursor.execute('DELETE FROM cases WHERE id=%s AND user_id=%s', (case_id, user['id']))
            db.commit()
            return jsonify({'success': True})

        cursor.execute('SELECT id, query, summary, created_at FROM results WHERE case_id=%s AND user_id=%s ORDER BY id ASC',
                       (case_id, user['id']))
        rows = cursor.fetchall()
        analyses = [{
            'id': row['id'],
            'query': row['query'],
            'summary': json.loads(row['summary']),
            'created_at': row['created_at']
        } for row in rows]
        return jsonify({'case': dict(case), 'analyses': analyses})
    except psycopg2.Error as e:
        db.rollback()
        return jsonify({'error': f'خطأ: {str(e)}'}), 500
    finally:
        cursor.close()


@app.route('/api/results/<int:result_id>/case', methods=['DELETE'])
@login_required
def remove_result_from_case(result_id):
    user = current_user()
    db = get_db()
    cursor = db.cursor()
    try:
        cursor.execute('UPDATE results SET case_id=NULL WHERE id=%s AND user_id=%s', (result_id, user['id']))
        if cursor.rowcount == 0:
            return jsonify({'error': 'النتيجة غير موجودة'}), 404
        db.commit()
        return jsonify({'success': True})
    except psycopg2.Error as e:
        db.rollback()
        return jsonify({'error': f'خطأ: {str(e)}'}), 500
    finally:
        cursor.close()


@app.route('/api/cases/<int:case_id>/compare', methods=['GET'])
@login_required
def compare_case(case_id):
    user = current_user()
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        cursor.execute('SELECT id, name, created_at FROM cases WHERE id=%s AND user_id=%s', (case_id, user['id']))
        case = cursor.fetchone()
        if case is None:
            return jsonify({'error': 'القضية غير موجودة'}), 404

        cursor.execute('SELECT id, query, payload, summary, created_at FROM results WHERE case_id=%s AND user_id=%s ORDER BY id ASC',
                       (case_id, user['id']))
        rows = cursor.fetchall()
        if not rows:
            return jsonify({'error': 'لا توجد تحليلات محفوظة لهذه القضية بعد'}), 404

        analyses = []
        all_tweets = []
        for idx, row in enumerate(rows, start=1):
            summary = json.loads(row['summary'])
            tweets = json.loads(row['payload'])
            all_tweets.extend(tweets)
            analyses.append({
                'id': row['id'],
                'label': f'تحليل {idx} — {row["query"]}',
                'query': row['query'],
                'summary': summary,
                'created_at': row['created_at'],
                'item_count': len(tweets)
            })

        latest = analyses[-1]
        first = analyses[0]
        sentiment_delta = {}
        for key in ('إيجابي', 'سلبي', 'محايد'):
            sentiment_delta[key] = (latest['summary'].get('sentiment', {}).get(key, 0) -
                                     first['summary'].get('sentiment', {}).get(key, 0))

        combined_summary = summary_of_tweets(all_tweets)

        return jsonify({
            'case': dict(case),
            'analyses': analyses,
            'tweets': all_tweets,
            'summary': combined_summary,
            'sentiment_delta': sentiment_delta,
            'query': case['name']
        })
    finally:
        cursor.close()


@app.route('/api/results/<int:result_id>/download')
@login_required
def download_result(result_id):
    user = current_user()
    db = get_db()
    cursor = db.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        cursor.execute('SELECT query, payload, summary FROM results WHERE id=%s AND user_id=%s',
                       (result_id, user['id']))
        row = cursor.fetchone()
        if row is None:
            return jsonify({'error': 'النتيجة غير موجودة'}), 404
        tweets = json.loads(row['payload'])
        summary = json.loads(row['summary'])
        pdf_bytes = build_pdf_report(
            user['username'],
            row['query'],
            'محفوظ',
            'ar',
            'كل الفترة',
            tweets,
            summary
        )
        filename = f'{user["username"]}_result_{result_id}.pdf'
        response = make_response(pdf_bytes)
        response.headers['Content-Type'] = 'application/pdf'
        response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
        return response
    finally:
        cursor.close()


@app.route('/api/admin/stats')
@admin_required
def admin_stats():
    db = get_db()
    cursor = db.cursor()
    try:
        cursor.execute('SELECT COUNT(*) FROM users')
        user_count = cursor.fetchone()[0]
        cursor.execute('SELECT COUNT(*) FROM results')
        result_count = cursor.fetchone()[0]
        return jsonify({'users': user_count, 'results': result_count})
    finally:
        cursor.close()


@app.route('/api/auth/register', methods=['POST'])
@admin_required
def admin_register():
    return manage_users()

@app.route("/collector")
def collector():
    return send_from_directory(".", "collector.html")


@app.route('/api/<path:path>')
def static_proxy(path):
    return send_from_directory('.', path)


@app.route('/')
def root():
    return send_from_directory('.', 'login.html')

@app.route("/collect", methods=["POST"])
def collect_data():

    global LAST_COLLECTED_COMMENTS

    try:

        # =====================================================
        # تحديد وضع الجمع
        # =====================================================

        mode = request.form.get("mode", "keyword").strip()

        print("\n" + "=" * 60)
        print("بدء عملية جمع تعليقات YouTube")
        print("الوضع:", mode)
        print("=" * 60)

        # =====================================================
        # وضع البحث بالكلمة المفتاحية
        # =====================================================

        if mode == "keyword":

            keyword = request.form.get(
                "keyword",
                ""
            ).strip()

            videos = int(
                request.form.get(
                    "videos",
                    5
                )
            )

            comments = int(
                request.form.get(
                    "comments",
                    100
                )
            )

            start_date = (
                request.form.get("start_date")
                or None
            )

            end_date = (
                request.form.get("end_date")
                or None
            )

            # -------------------------------------------------
            # التحقق من البيانات
            # -------------------------------------------------

            if not keyword:

                return jsonify({
                    "success": False,
                    "message": "يرجى إدخال كلمة البحث"
                }), 400

            if videos <= 0:

                return jsonify({
                    "success": False,
                    "message": "عدد الفيديوهات يجب أن يكون أكبر من صفر"
                }), 400

            if comments <= 0:

                return jsonify({
                    "success": False,
                    "message": "عدد التعليقات يجب أن يكون أكبر من صفر"
                }), 400

            print("وضع الجمع: Keyword")
            print("الكلمة:", keyword)
            print("عدد الفيديوهات:", videos)
            print("عدد التعليقات لكل فيديو:", comments)
            print("من تاريخ:", start_date)
            print("إلى تاريخ:", end_date)

            # -------------------------------------------------
            # جمع التعليقات
            # -------------------------------------------------

            df = collect(
                keyword,
                videos,
                comments,
                start_date,
                end_date
            )
            print("========== DEBUG ==========")
            print("DF TYPE:", type(df))
            print("DF SHAPE:", df.shape)
            print("DF COLUMNS:", df.columns.tolist())
            print("DF EMPTY:", df.empty)
            print("DF HEAD:")
            print(df.head())
            print("===========================")
        # =====================================================
        # وضع فيديو محدد
        # =====================================================

        elif mode == "video":

            video_url = request.form.get(
                "video_url",
                ""
            ).strip()

            comments = int(
                request.form.get(
                    "video_comments",
                    100
                )
            )

            start_date = (
                request.form.get(
                    "video_start_date"
                )
                or None
            )

            end_date = (
                request.form.get(
                    "video_end_date"
                )
                or None
            )

            # -------------------------------------------------
            # التحقق من البيانات
            # -------------------------------------------------

            if not video_url:

                return jsonify({
                    "success": False,
                    "message": "يرجى إدخال رابط الفيديو"
                }), 400

            if comments <= 0:

                return jsonify({
                    "success": False,
                    "message": "عدد التعليقات يجب أن يكون أكبر من صفر"
                }), 400

            print("وضع الجمع: Video")
            print("الرابط:", video_url)
            print("عدد التعليقات:", comments)
            print("من تاريخ:", start_date)
            print("إلى تاريخ:", end_date)

            # -------------------------------------------------
            # جمع التعليقات
            # -------------------------------------------------

            df = collect_from_video(
                video_url,
                comments,
                start_date,
                end_date
            )
            print("========== DEBUG ==========")
            print("DF TYPE:", type(df))
            print("DF SHAPE:", df.shape)
            print("DF COLUMNS:", df.columns.tolist())
            print("DF EMPTY:", df.empty)
            print("DF HEAD:")
            print(df.head())
            print("===========================")
        # =====================================================
        # وضع غير معروف
        # =====================================================

        else:

            return jsonify({
                "success": False,
                "message": "وضع الجمع غير صحيح"
            }), 400

        # =====================================================
        # Debug
        # =====================================================

        print("\n" + "-" * 60)
        print("نتيجة الجمع")
        print("-" * 60)

        print("نوع البيانات:", type(df))

        if df is None:

            print("DataFrame = None")

            return jsonify({
                "success": False,
                "message": "لم يتم إرجاع أي بيانات من جامع التعليقات",
                "comments": 0
            }), 400

        print("عدد الصفوف:", len(df))
        print("الأعمدة:", df.columns.tolist())

        # =====================================================
        # التأكد من وجود عمود comment
        # =====================================================

        if "comment" not in df.columns:

            print(
                "ERROR: عمود comment غير موجود"
            )

            return jsonify({
                "success": False,
                "message": "لم يتم العثور على عمود التعليقات",
                "comments": 0,
                "columns": df.columns.tolist()
            }), 400

        # =====================================================
        # التأكد من وجود تعليقات
        # =====================================================

            if "comment" not in df.columns:

                print("ERROR: comment column is missing")
                print("Columns:", df.columns.tolist())

                return jsonify({
                    "success": False,
                    "message": "بيانات التعليقات غير صحيحة",
                    "comments": 0,
                    "columns": df.columns.tolist()
            }), 400


        if df.empty:

            print("لم يتم العثور على أي تعليق ضمن الفترة المحددة.")

            return jsonify({
                "success": False,
                "message": "لم يتم العثور على أي تعليقات ضمن الفترة المحددة",
                "comments": 0
            }), 404

        # =====================================================
        # تنظيف البيانات
        # =====================================================

        clean_df = df[
            ["comment"]
        ].copy()

        # تغيير comment إلى text
        clean_df.rename(
            columns={
                "comment": "text"
            },
            inplace=True
        )

        # حذف القيم الفارغة
        clean_df.dropna(
            subset=["text"],
            inplace=True
        )

        # تحويل إلى نص
        clean_df["text"] = clean_df[
            "text"
        ].astype(str)

        # حذف النصوص الفارغة
        clean_df = clean_df[
            clean_df["text"].str.strip() != ""
        ]

        # =====================================================
        # التأكد من وجود بيانات بعد التنظيف
        # =====================================================

        if clean_df.empty:

            print(
                "لا توجد تعليقات صالحة بعد التنظيف."
            )

            return jsonify({
                "success": False,
                "message": "لم يتم العثور على تعليقات صالحة",
                "comments": 0
            }), 404

        # =====================================================
        # إنشاء مجلد exports
        # =====================================================

        os.makedirs(
            "exports",
            exist_ok=True
        )

        # =====================================================
        # مسار الملف
        # =====================================================

        filepath = os.path.join(
            "exports",
            "youtube_comments.csv"
        )

        # =====================================================
        # حفظ CSV
        # =====================================================

        clean_df.to_csv(
            filepath,
            index=False,
            encoding="utf-8-sig"
        )

        # =====================================================
        # حفظ البيانات للاستخدام المباشر
        # =====================================================

        LAST_COLLECTED_COMMENTS = clean_df

        # =====================================================
        # إحصائيات
        # =====================================================

        total_comments = len(
            clean_df
        )

        print("\n" + "=" * 60)
        print("تم جمع التعليقات بنجاح")
        print("=" * 60)

        print(
            "عدد التعليقات:",
            total_comments
        )

        print(
            "الملف:",
            filepath
        )

        print("=" * 60)

        # =====================================================
        # إرسال النتيجة إلى JavaScript
        # =====================================================

        return jsonify({

            "success": True,

            "message": "تم جمع التعليقات بنجاح",

            "comments": total_comments,

            "download": "/download"

        })

    # =========================================================
    # معالجة الأخطاء
    # =========================================================

    except ValueError as e:

        print(
            "ValueError:",
            str(e)
        )

        return jsonify({

            "success": False,

            "message": str(e),

            "comments": 0

        }), 400

    except Exception as e:

        print("\n" + "=" * 60)
        print("ERROR أثناء جمع البيانات")
        print("=" * 60)

        print(
            type(e).__name__,
            ":",
            str(e)
        )

        print("=" * 60)

        return jsonify({

            "success": False,

            "message": str(e),

            "comments": 0

        }), 500
@app.route("/download")
def download():

    return send_file(
        os.path.join("exports", "youtube_comments.csv"),
        as_attachment=True
    )
if __name__ == '__main__':
    load_model_predictor()
    ml_models.load_models()
    with app.app_context():
        init_db()
    app.run(host='0.0.0.0', port=5000, debug=os.environ.get('FLASK_DEBUG', '').lower() == 'true')

