from server.api import app

def start_server():
    app.run(host='127.0.0.1', port=5000)

if __name__ == '__main__':
    start_server()
