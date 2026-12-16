// =========================
// عناصر الصفحة
// =========================

const keywordRadio = document.querySelector('input[value="keyword"]');
const videoRadio = document.querySelector('input[value="video"]');

const keywordSection = document.getElementById("keyword-section");
const videoSection = document.getElementById("video-section");

const collectBtn = document.getElementById("collectBtn");

const progressContainer = document.getElementById("progress-container");
const progressBar = document.getElementById("progressBar");
const progressText = document.getElementById("progressText");

const resultContainer = document.getElementById("result-container");
const totalComments = document.getElementById("totalComments");
const downloadBtn = document.getElementById("downloadBtn");

const analyzeBtn = document.getElementById("analyzeBtn");


// =========================
// تغيير طريقة الجمع
// =========================

keywordRadio.addEventListener("change", () => {

    keywordSection.style.display = "block";
    videoSection.style.display = "none";

});


videoRadio.addEventListener("change", () => {

    keywordSection.style.display = "none";
    videoSection.style.display = "block";

});


// =========================
// الضغط على Collect
// =========================

collectBtn.addEventListener("click", async () => {

    // إخفاء النتيجة القديمة
    resultContainer.style.display = "none";

    // إظهار التقدم
    progressContainer.style.display = "block";

    progressText.textContent = "Collecting comments...";

    // تعطيل الأزرار
    collectBtn.disabled = true;

    if (analyzeBtn) {
        analyzeBtn.disabled = true;
    }

    // إنشاء FormData
    const formData = new FormData();


    // =====================================================
    // البحث بالكلمة المفتاحية
    // =====================================================

    if (keywordRadio.checked) {

        const keyword =
            document.getElementById("keyword").value.trim();

        const videos =
            document.getElementById("videos").value;

        const comments =
            document.getElementById("comments").value;

        const startDate =
            document.getElementById("start_date").value;

        const endDate =
            document.getElementById("end_date").value;


        // التحقق من الكلمة
        if (!keyword) {

            alert("يرجى إدخال كلمة البحث");

            collectBtn.disabled = false;
            progressContainer.style.display = "none";

            return;
        }


        formData.append(
            "mode",
            "keyword"
        );

        formData.append(
            "keyword",
            keyword
        );

        formData.append(
            "videos",
            videos
        );

        formData.append(
            "comments",
            comments
        );

        formData.append(
            "start_date",
            startDate
        );

        formData.append(
            "end_date",
            endDate
        );

    }


    // =====================================================
    // فيديو محدد
    // =====================================================

    else {

        const videoUrl =
            document.getElementById("video_url").value.trim();

        const comments =
            document.getElementById("video_comments").value;

        const startDate =
            document.getElementById("video_start_date").value;

        const endDate =
            document.getElementById("video_end_date").value;


        // التحقق من الرابط
        if (!videoUrl) {

            alert("يرجى إدخال رابط YouTube");

            collectBtn.disabled = false;
            progressContainer.style.display = "none";

            return;
        }


        formData.append(
            "mode",
            "video"
        );

        formData.append(
            "video_url",
            videoUrl
        );

        formData.append(
            "video_comments",
            comments
        );

        formData.append(
            "video_start_date",
            startDate
        );

        formData.append(
            "video_end_date",
            endDate
        );
    }


    // =====================================================
    // إرسال الطلب إلى Flask
    // =====================================================

    try {

        const response = await fetch(
            "/collect",
            {
                method: "POST",
                body: formData
            }
        );


        // محاولة قراءة JSON
        const data = await response.json();


        console.log(
            "Collect response:",
            data
        );


        // =================================================
        // نجاح
        // =================================================

        if (
            response.ok &&
            data.success
        ) {

            console.log(
                "عدد التعليقات:",
                data.comments
            );

            console.log(
                "رابط التحميل:",
                data.download
            );


            // إخفاء التقدم
            progressContainer.style.display = "none";


            // إظهار النتيجة
            resultContainer.style.display = "block";


            // عدد التعليقات
            totalComments.textContent =
                data.comments ?? 0;


            // رابط التحميل
            if (data.download) {

                downloadBtn.href =
                    data.download;

            }


            // تفعيل زر التحليل
            if (analyzeBtn) {

                analyzeBtn.disabled = false;

            }


            progressText.textContent =
                "Collection completed successfully.";


        }


        // =================================================
        // فشل
        // =================================================

        else {

            console.error(
                "Collect error:",
                data.message
            );


            progressContainer.style.display =
                "none";


            resultContainer.style.display =
                "none";


            totalComments.textContent =
                "0";


            if (analyzeBtn) {

                analyzeBtn.disabled = true;

            }


            alert(
                data.message ||
                "حدث خطأ أثناء جمع التعليقات"
            );
        }


    }


    // =====================================================
    // خطأ في الاتصال
    // =====================================================

    catch (error) {

        console.error(
            "Request error:",
            error
        );


        progressContainer.style.display =
            "none";


        resultContainer.style.display =
            "none";


        totalComments.textContent =
            "0";


        if (analyzeBtn) {

            analyzeBtn.disabled = true;

        }


        alert(
            "حدث خطأ في الاتصال بالخادم"
        );

    }


    // =====================================================
    // إعادة تفعيل زر الجمع
    // =====================================================

    finally {

        collectBtn.disabled = false;

    }

});


// =========================================================
// زر التحليل
// =========================================================

if (analyzeBtn) {

    analyzeBtn.onclick = function () {

        const fileUrl =
            downloadBtn.getAttribute("href");


        // التأكد من وجود الملف
        if (
            !fileUrl ||
            fileUrl === "#"
        ) {

            alert(
                "لا يوجد ملف CSV للتحليل"
            );

            return;
        }


        // حذف أي تحليل قديم
        sessionStorage.removeItem(
            "batchData"
        );

        sessionStorage.removeItem(
            "reportData"
        );

        localStorage.removeItem(
            "lastReport"
        );


        // حفظ ملف YouTube
        sessionStorage.setItem(
            "youtubeFile",

            JSON.stringify({

                url: fileUrl,

                source: "youtube"

            })
        );


        // الانتقال للتحليل
        window.location.href =
            "batch.html";

    };

}