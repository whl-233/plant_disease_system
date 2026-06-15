// =========================
// 分类
// =========================

async function classifyImage() {

    let fileInput =
        document.getElementById("clsImage");

    let model =
        document.getElementById("clsModel").value;

    let file = fileInput.files[0];

    let formData = new FormData();

    formData.append("image", file);

    formData.append("model", model);

    let response = await fetch(

        "/classify",

        {
            method: "POST",

            body: formData
        }
    );

    let result = await response.json();

    document.getElementById(
        "classResult"
    ).innerText = result.class;

    // 显示图片
    document.getElementById(
        "classResultImage"
    ).src =
        result.image_url + "?" + new Date().getTime();
}

// =========================
// 检测
// =========================

async function detectImage() {

    let fileInput =
        document.getElementById("detImage");

    let model =
        document.getElementById("detModel").value;

    let file = fileInput.files[0];

    let formData = new FormData();

    formData.append("image", file);

    formData.append("model", model);

    let response = await fetch(

        "/detect",

        {
            method: "POST",

            body: formData
        }
    );

    let result = await response.json();

    document.getElementById(
        "detectResultImage"
    ).src = result.image_url + "?" + new Date().getTime();
}

async function generateGrid() {

    let response = await fetch(
        "/generate_grid",
        {
            method:"POST"
        }
    );

    let result = await response.json();

    document.getElementById(
        "gridResultImage"
    ).src =
        result.image_url +
        "?" +
        new Date().getTime();
}

async function generateGradcam() {

    let fileInput =
        document.getElementById(
            "camImage"
        );

    let file =
        fileInput.files[0];

    let formData =
        new FormData();

    formData.append(
        "image",
        file
    );

    let response =
        await fetch(

            "/generate_cam",

            {
                method:"POST",
                body:formData
            }
        );

    let result =
        await response.json();

    document.getElementById(
        "camOriginal"
    ).src =
        result.original +
        "?" +
        new Date().getTime();

    document.getElementById(
        "camHeatmap"
    ).src =
        result.heatmap +
        "?" +
        new Date().getTime();

    document.getElementById(
        "camOverlay"
    ).src =
        result.overlay +
        "?" +
        new Date().getTime();
}