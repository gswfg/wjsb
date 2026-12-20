import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from config import FRONTEND_DIST, SESSION_SECRET, UPLOAD_DIR
from routers import admin, auth, chat, feedback, predict, profile, records, shop
from seed import seed


@asynccontextmanager
async def lifespan(app: FastAPI):
    seed()
    yield


app = FastAPI(title='文具图像识别（FastAPI + Vue）', version='1.0.0', lifespan=lifespan)
# 不设置 max_age：默认会话 Cookie 关掉浏览器即失效；长期登录由登录页「记住我」控制
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET, same_site='lax', max_age=None)

app.include_router(auth.router)
app.include_router(predict.router)
app.include_router(records.router)
app.include_router(chat.router)
app.include_router(profile.router)
app.include_router(feedback.router)
app.include_router(admin.router)
app.include_router(shop.router)


@app.get('/uploads/{filename}', include_in_schema=False)
def uploaded_file(filename: str):
    path = os.path.join(UPLOAD_DIR, os.path.basename(filename))
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail='文件不存在')
    return FileResponse(path)


# ---------- 部署前端（npm run build 后由后端直接托管） ----------
if os.path.isdir(FRONTEND_DIST):
    assets_dir = os.path.join(FRONTEND_DIST, 'assets')
    if os.path.isdir(assets_dir):
        app.mount('/assets', StaticFiles(directory=assets_dir), name='assets')

    @app.get('/{full_path:path}', include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith('api/'):
            raise HTTPException(status_code=404, detail='接口不存在')
        file_path = os.path.join(FRONTEND_DIST, full_path)
        if full_path and os.path.isfile(file_path):
            return FileResponse(file_path)
        return FileResponse(os.path.join(FRONTEND_DIST, 'index.html'))


if __name__ == '__main__':
    import uvicorn
    print('FastAPI + Vue 网页版启动：http://127.0.0.1:5001')
    print('管理员账号：admin / admin123')
    uvicorn.run('main:app', host='127.0.0.1', port=5001, reload=False)
