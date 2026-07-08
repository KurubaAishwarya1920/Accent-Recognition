(function () {
    "use strict";

    document.documentElement.classList.add("js-ready");

    var main = document.getElementById("main");
    if (main) {
        main.setAttribute("data-loaded", "true");
    }

    document.querySelectorAll(".animate-in").forEach(function (el, i) {
        el.style.animationDelay = Math.min(i * 0.04, 0.2) + "s";
    });
})();
