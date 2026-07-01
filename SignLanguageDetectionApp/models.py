import pymysql as mycon
import base64
import os  
import cv2
from django.core.files.storage import FileSystemStorage
def connect():
    try:
        con = mycon.connect(
            host='mysql-2a3e0f01-sign-6884.d.aivencloud.com',
            user='avnadmin',
            password='AVNS_7ZoRm2nSFOburn2iKBh',
            database='defaultdb',
            port=14240,
            ssl_disabled=False,   # Required for Aiven
            ssl_verify_cert=False # Disable verify if you don’t have certs
        )
        print(" MySQL connection established")
        return con
    except mycon.Error as e:
        print(" MySQL connection failed:", e)
        return None 
def checkUserid(userid="NA"):
    conn = connect()
    #integrated security 
    cursor = conn.cursor() 
    cursor.execute("select userid from users where userid='"+userid.strip()+"';")
    uid="NA"
    for row in cursor: 
        uid=row[0]
        print(uid)
    conn.close()
    return uid 
def insertUserDetails(
    userid, usernm, usertype, 
    mobileno, emailid,  
    userstatus, photo,  tbl,pswd):
     
    conn = connect()
    cursor = conn.cursor()

    sql = """
        INSERT INTO """+tbl+"""
        (userid, usernm, usertype,   mobileno,
         emailid,  userstatus, photo )
        VALUES (%s,%s,%s,%s,%s,%s,%s)
    """

    cursor.execute(sql, (
        userid, usernm, usertype,  
        mobileno, emailid,  
        userstatus, photo 
    ))
    sql2 = """
            INSERT INTO users
            (userid, usernm, pswd, usertype, userstatus, email)
            VALUES (%s,%s,%s,%s,%s,%s)
        """

    cursor.execute(sql2, (
        userid, usernm, pswd, usertype, userstatus, emailid
    ))
    conn.commit()
    conn.close()
def login(userid="NA", pass1="NA"):
    val = []
    conn = connect()
    cursor = conn.cursor()
    try:
        # Call the stored procedure directly
        cursor.callproc('userlogin', [userid, pass1])

        # Fetch all data returned by the stored procedure
        val = cursor.fetchall()
        print("Fetched:", val)

        conn.commit()
    except Exception as e:
        print("Error while executing stored procedure:", e)
    finally:
        cursor.close()
        conn.close()

    return val
def getUserPhoto(userid, usertype):
    conn = connect()
    cursor = conn.cursor()

    cursor.callproc('getUserPhoto', (userid, usertype))
    result = cursor.fetchone()    

    conn.close()

    if result:
        return result[0]
    return "NA"
def getUsers1():
    conn = connect()
    #integrated security 
    cursor = conn.cursor() 
    cursor.execute('select userid,usernm from userdetails;')
    data=cursor.fetchall()
    conn.close()
    return data
def getUsers():
    conn = connect()
    #integrated security 
    cursor = conn.cursor() 
    cursor.execute('select usernm,mobileno,emailid,photo from userdetails;')
    data=cursor.fetchall()
    conn.close()
    return data
def handle_uploaded_photo(file, userid):
    fs = FileSystemStorage(location='static/uploads')
    filename = userid + "_" + file.name
    file_path = fs.save(filename, file)
    print("in file upload photo")
    print(file_path)
    return fs.url(file_path)   # returns path like /static/uploads/xxx.jpg
def preprocess_on_upload(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return

    img = cv2.resize(img, (224, 224))
    img = cv2.GaussianBlur(img, (3, 3), 0)

    cv2.imwrite(img_path, img)
def extract_phrases(sentence, available_phrases):
    sentence = sentence.lower()
    used = []
    result = []

    for phrase in sorted(available_phrases, key=len, reverse=True):
        if phrase.replace("_", " ") in sentence:
            result.append(phrase)
            sentence = sentence.replace(phrase.replace("_", " "), "")
            used.append(phrase)

    for word in sentence.split():
        if word in available_phrases and word not in used:
            result.append(word)

    return result
# ==================================
# INSERT MESSAGE
# ==================================

def insert_message(sender_id, receiver_id, subject, message, image_paths, msg_type):

    con = connect()
    cur = con.cursor()

    sql = """
    INSERT INTO user_messages
    (sender_id,receiver_id,subject,message,image_paths,msg_type)
    VALUES(%s,%s,%s,%s,%s,%s)
    """

    cur.execute(sql,(sender_id,receiver_id,subject,message,image_paths,msg_type))

    con.commit()

    return True



# ==================================
# GET INBOX
# ==================================

def get_inbox(userid):

    con = connect()
    cur = con.cursor()

    sql = """
    SELECT *
    FROM user_messages
    WHERE receiver_id=%s
    ORDER BY msg_id DESC
    """

    cur.execute(sql,(userid,))

    data = cur.fetchall()

    return data



# ==================================
# GET SENT ITEMS
# ==================================

def get_sent_items(userid):

    con = connect()
    cur = con.cursor()

    sql = """
    SELECT *
    FROM user_messages
    WHERE sender_id=%s
    ORDER BY msg_id DESC
    """

    cur.execute(sql,(userid,))

    data = cur.fetchall()

    return data



# ==================================
# GET MESSAGE DETAIL
# ==================================

def get_message(msg_id):

    con = connect()
    cur = con.cursor()

    sql = """
    SELECT *
    FROM user_messages
    WHERE msg_id=%s
    """

    cur.execute(sql,(msg_id,))

    data = cur.fetchone()

    return data



# ==================================
# MARK MESSAGE AS READ
# ==================================

def mark_as_read(msg_id):

    con = connect()
    cur = con.cursor()

    sql = """
    UPDATE user_messages
    SET status='read'
    WHERE msg_id=%s
    """

    cur.execute(sql,(msg_id,))

    con.commit()

    return True