import { app } from "../../scripts/app.js";

/**
 * Load Audio（None占位）的前端扩展。
 *
 * 内置的上传/预览逻辑只特判「值为 'none' 且下拉列表仅有这一项」的情况，
 * 本节点的占位项是 "[None] 不使用音频" 且列表还有真实文件，
 * 因此选中占位项时前端仍会尝试按文件名加载预览（得到 404）。
 * 这里在选中占位项时清空播放器（与内置空播放器的样式一致），
 * 切回真实文件时交还内置逻辑设置预览地址。
 */

const NODE_NAME = "EasyLoadAudio";
const NONE_OPTION = "[None] 不使用音频";

function clearPlayer(uiWidget) {
    if (!uiWidget || !uiWidget.element) return;
    uiWidget.element.removeAttribute("src");
    uiWidget.element.classList.add("empty-audio-widget");
}

app.registerExtension({
    name: "EasyUI.EasyLoadAudio",
    async nodeCreated(node) {
        if (node.comfyClass !== NODE_NAME) return;
        setTimeout(() => {
            const audioWidget = node.widgets?.find((w) => w.name === "audio");
            const uiWidget = node.widgets?.find((w) => w.name === "audioUI");
            if (!audioWidget || !uiWidget) return;

            const sync = () => {
                if (audioWidget.value === NONE_OPTION) clearPlayer(uiWidget);
            };
            // 初始状态 + 每次切换选项后同步（保留内置的上传/预览回调）
            sync();
            const origCallback = audioWidget.callback;
            audioWidget.callback = function (...args) {
                const out = origCallback?.apply(this, args);
                sync();
                return out;
            };
        }, 0);
    },
});
